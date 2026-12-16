#!/usr/bin/env python3
# Origin: own (ArcHitecture)
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
"""Phase DS-3 (Gate DS3-0): Pure-stdlib official MIT DSpark (`dflash` / BACKBONE_DSV41) + MXFP4 math verification.

Zero external Python dependencies (pure standard library).
Builds a synthetic 3-layer DSpark GGUF v3 using exact production tensor types:
  * Routed Experts (9 tensors): GGML_TYPE_MXFP4 (39, 32 elems / 17 B, split-half [j, j+16])
  * Markov heads (2 tensors):   GGML_TYPE_BF16  (30)
  * Attention / Shared / fc / norm / mHC / conf_proj: GGML_TYPE_F32 (0)
Runs independent pure-Python ground-truth matching `ggml-org/llama.cpp` `src/models/dspark.cpp` (`graph_dsv41` +
`build_dspark_markov_head`), invokes `archi_mxfp4_test --dspark-verify`, and asserts:
  * All 5 block positions biased logits rel_L2 <= 1e-5
  * All 5 block positions confidence conf_i abs_err <= 1e-5
  * Draft token IDs 5/5 exact match
  * Confidence threshold `p_min` early truncation exact match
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

ROOT = pathlib.Path(__file__).resolve().parent.parent

KVALUES_MXFP4 = [0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 0.0, -1.0, -2.0, -3.0, -4.0, -6.0, -8.0, -12.0]


def _find_bin(name: str) -> pathlib.Path | None:
    for sub in ("build", "build-e12-verify", "build-release", "build_258v"):
        for ext in (".exe", ""):
            p = ROOT / sub / f"{name}{ext}"
            if p.is_file():
                return p
    return None


def _run_env() -> dict[str, str]:
    env = dict(os.environ)
    for cand in (
        r"C:\Program Files (x86)\Intel\oneAPI\compiler\latest\bin",
        r"C:\Program Files (x86)\Intel\oneAPI\compiler\latest\windows\bin",
    ):
        if os.path.isdir(cand) and cand not in env.get("PATH", ""):
            env["PATH"] = cand + os.pathsep + env.get("PATH", "")
    return env


def pack_f32_flat(vals: list[float]) -> bytes:
    return struct.pack(f"<{len(vals)}f", *vals)


def e8m0_to_fp32_half(e: int) -> float:
    bits = (0x00200000 << e) if e < 2 else ((e - 1) << 23)
    return struct.unpack("<f", struct.pack("<I", bits))[0]


def quantize_mxfp4_rows(rows: list[list[float]]) -> tuple[bytes, list[list[float]]]:
    """Quantize [N][K] to GGML_TYPE_MXFP4 (39) split-half [j, j+16] and return (raw_bytes, dequant_rows)."""
    out = bytearray()
    deq_rows: list[list[float]] = []
    for row in rows:
        K = len(row)
        assert K % 32 == 0
        nb = K // 32
        drow = [0.0] * K
        for b in range(nb):
            blk = row[b * 32 : (b + 1) * 32]
            amax = max(abs(x) for x in blk)
            if amax > 0.0:
                ei = int(math.floor(math.log2(amax))) - 2 + 127
                ei = max(0, min(254, ei))
            else:
                ei = 0
            d = e8m0_to_fp32_half(ei)
            grid = [kv * d for kv in KVALUES_MXFP4]
            idxs = [min(range(16), key=lambda k: abs(v - grid[k])) for v in blk]
            out.append(ei)
            for j in range(16):
                lo = idxs[j]
                hi = idxs[j + 16]
                out.append(lo | (hi << 4))
                drow[b * 32 + j] = grid[lo]
                drow[b * 32 + j + 16] = grid[hi]
        deq_rows.append(drow)
    return bytes(out), deq_rows


def to_bf16_rows(rows: list[list[float]]) -> tuple[bytes, list[list[float]]]:
    out = bytearray()
    deq: list[list[float]] = []
    for row in rows:
        drow = []
        for v in row:
            u32 = struct.unpack("<I", struct.pack("<f", v))[0]
            u16 = (u32 >> 16) & 0xFFFF
            out += struct.pack("<H", u16)
            drow.append(struct.unpack("<f", struct.pack("<I", u16 << 16))[0])
        deq.append(drow)
    return bytes(out), deq


def dot(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def matvec(W: list[list[float]], x: list[float]) -> list[float]:
    return [dot(row, x) for row in W]


def rms_norm_vec(x: list[float], w: list[float] | None, eps: float = 1e-20) -> list[float]:
    ms = sum(v * v for v in x) / float(len(x))
    inv = 1.0 / math.sqrt(ms + eps)
    if w is None:
        return [v * inv for v in x]
    return [v * inv * wi for v, wi in zip(x, w)]


def tail_rope_vec(x: list[float], pos: int, rope_dim: int = 64, base: float = 10000.0, inverse: bool = False) -> list[float]:
    y = list(x)
    off = len(y) - rope_dim
    half = rope_dim // 2
    for i in range(half):
        inv_f = base ** (-2.0 * i / rope_dim)
        theta = float(pos) * inv_f
        c = math.cos(theta)
        s = -math.sin(theta) if inverse else math.sin(theta)
        x0 = y[off + 2 * i]
        x1 = y[off + 2 * i + 1]
        y[off + 2 * i] = x0 * c - x1 * s
        y[off + 2 * i + 1] = x0 * s + x1 * c
    return y


def mhc_compute_mix_single(H_t: list[list[float]], fn: list[list[float]], base: list[float], scale: list[float],
                           rms_eps: float = 1e-20, hc_eps: float = 1e-6, iters: int = 20):
    HC = len(H_t)
    flat = [v for stream in H_t for v in stream]
    xn = rms_norm_vec(flat, None, rms_eps)
    m = matvec(fn, xn)
    pre = [1.0 / (1.0 + math.exp(-(m[i] * scale[0] + base[i]))) + hc_eps for i in range(HC)]
    post = [2.0 / (1.0 + math.exp(-(m[HC + i] * scale[1] + base[HC + i]))) for i in range(HC)]
    mat = [[0.0] * HC for _ in range(HC)]
    for j in range(HC):
        row = [m[2 * HC + j * HC + i] * scale[2] + base[2 * HC + j * HC + i] for i in range(HC)]
        rm = max(row)
        ex = [math.exp(v - rm) for v in row]
        s = sum(ex)
        for i in range(HC):
            mat[j][i] = ex[i] / s + hc_eps
    for i in range(HC):
        cs = sum(mat[j][i] for j in range(HC)) + hc_eps
        for j in range(HC):
            mat[j][i] /= cs
    for _ in range(iters - 1):
        for j in range(HC):
            rs = sum(mat[j]) + hc_eps
            for i in range(HC):
                mat[j][i] /= rs
        for i in range(HC):
            cs = sum(mat[j][i] for j in range(HC)) + hc_eps
            for j in range(HC):
                mat[j][i] /= cs
    return pre, post, mat


def asym_swiglu_vec(g: list[float], u: list[float], lim: float = 10.0) -> list[float]:
    out = []
    for gv, uv in zip(g, u):
        gc = min(gv, lim)
        uc = max(-lim, min(lim, uv))
        out.append((gc / (1.0 + math.exp(-gc))) * uc)
    return out


def write_gguf_v3(path: pathlib.Path, kvs: list[tuple[str, int, bytes]], tensors: list[tuple[str, list[int], int, bytes]]):
    def pack_str(s: str) -> bytes:
        b = s.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    buf = bytearray()
    buf += struct.pack("<IIQQ", 0x46554747, 3, len(tensors), len(kvs))
    for k, vt, raw in kvs:
        buf += pack_str(k) + struct.pack("<I", vt) + raw

    align = 32
    cur_off = 0
    payloads = []
    for name, dims, tid, data in tensors:
        buf += pack_str(name) + struct.pack("<I", len(dims))
        for d in dims:
            buf += struct.pack("<Q", d)
        buf += struct.pack("<IQ", tid, cur_off)
        payloads.append((cur_off, data))
        cur_off = ((cur_off + len(data) + align - 1) // align) * align

    pad0 = ((len(buf) + align - 1) // align) * align - len(buf)
    buf += b"\x00" * pad0
    data_start = len(buf)
    for off, data in payloads:
        need_pad = (data_start + off) - len(buf)
        if need_pad > 0:
            buf += b"\x00" * need_pad
        buf += data
    path.write_bytes(bytes(buf))


def test_ds4_dspark_math_parity():
    bin_path = _find_bin("archi_mxfp4_test")
    if bin_path is None:
        pytest.skip("archi_mxfp4_test binary not built")

    rng = random.Random(20261216)

    def rvec(n: int, scale: float = 0.08, bias: float = 0.0) -> list[float]:
        return [bias + rng.gauss(0.0, scale) for _ in range(n)]

    def rmat(rows: int, cols: int, scale: float = 0.08) -> list[list[float]]:
        return [rvec(cols, scale) for _ in range(rows)]

    def flat2(m: list[list[float]]) -> list[float]:
        return [v for r in m for v in r]

    n_layers = 3
    block_size = 5
    D = 32
    HC = 4
    n_head = 16
    d_kv = 512  # matches Csa2GqaAttnDeRopeKernel
    q_lora = 32
    o_groups = 2
    o_lora = 32
    swa_window = 128
    d_ff = 32
    n_expert = 8
    expert_used = 3
    rope_dim = 64
    markov_rank = 32
    vocab = 128
    mask_token_id = 127
    n_ctx = 4
    anchor_tok = 11
    eps = 1e-20
    hc_eps = 1e-6

    tok_embd = rmat(vocab, D, 0.25)
    output_w = rmat(vocab, D, 0.20)
    target_feats = rmat(n_ctx, 3 * D, 0.30)

    fc_w = rmat(D, 3 * D, 0.10)
    enc_norm = rvec(D, 0.05, 1.0)
    out_norm = rvec(D, 0.05, 1.0)
    markov_w1_raw, markov_w1 = to_bf16_rows(rmat(vocab, markov_rank, 0.25))
    markov_w2_raw, markov_w2 = to_bf16_rows(rmat(vocab, markov_rank, 0.25))
    conf_proj = rvec(D + markov_rank, 0.15)

    gguf_tensors: list[tuple[str, list[int], int, bytes]] = [
        ("fc.weight", [3 * D, D], 0, pack_f32_flat(flat2(fc_w))),
        ("enc.output_norm.weight", [D], 0, pack_f32_flat(enc_norm)),
        ("output_norm.weight", [D], 0, pack_f32_flat(out_norm)),
        ("markov_w1.weight", [markov_rank, vocab], 30, markov_w1_raw),
        ("markov_w2.weight", [markov_rank, vocab], 30, markov_w2_raw),
        ("conf_proj.weight", [D + markov_rank, 1], 0, pack_f32_flat(conf_proj)),
    ]

    layers = []
    g_in = (n_head // o_groups) * d_kv
    for il in range(n_layers):
        p = f"blk.{il}."
        L = {}
        L["attn_norm"] = rvec(D, 0.05, 1.0)
        L["attn_sinks"] = rvec(n_head, 0.2)
        L["wq_a"] = rmat(q_lora, D, 0.10)
        L["attn_q_a_norm"] = rvec(q_lora, 0.05, 1.0)
        L["wq_b"] = rmat(n_head * d_kv, q_lora, 0.03)
        L["wkv"] = rmat(d_kv, D, 0.06)
        L["attn_kv_a_norm"] = rvec(d_kv, 0.05, 1.0)
        L["wo_a"] = [rmat(o_lora, g_in, 0.02) for _ in range(o_groups)]
        L["wo_b"] = rmat(D, o_groups * o_lora, 0.08)
        L["hc_attn_fn"] = rmat(24, HC * D, 0.05)
        L["hc_attn_base"] = rvec(24, 0.1)
        L["hc_attn_scale"] = [0.2, 0.3, 0.2]
        L["hc_ffn_fn"] = rmat(24, HC * D, 0.05)
        L["hc_ffn_base"] = rvec(24, 0.1)
        L["hc_ffn_scale"] = [0.2, 0.3, 0.2]
        L["ffn_norm"] = rvec(D, 0.05, 1.0)
        L["ffn_gate_inp"] = rmat(n_expert, D, 0.15)
        L["exp_probs_b"] = rvec(n_expert, 0.05)
        L["sh_gate"] = rmat(d_ff, D, 0.08)
        L["sh_up"] = rmat(d_ff, D, 0.08)
        L["sh_down"] = rmat(D, d_ff, 0.08)

        g_all_rows = rmat(n_expert * d_ff, D, 0.15)
        u_all_rows = rmat(n_expert * d_ff, D, 0.15)
        d_all_rows = rmat(n_expert * D, d_ff, 0.15)
        g_raw, g_deq = quantize_mxfp4_rows(g_all_rows)
        u_raw, u_deq = quantize_mxfp4_rows(u_all_rows)
        d_raw, d_deq = quantize_mxfp4_rows(d_all_rows)
        L["ex_gate"] = [g_deq[e * d_ff : (e + 1) * d_ff] for e in range(n_expert)]
        L["ex_up"] = [u_deq[e * d_ff : (e + 1) * d_ff] for e in range(n_expert)]
        L["ex_down"] = [d_deq[e * D : (e + 1) * D] for e in range(n_expert)]
        layers.append(L)

        wo_a_flat = [v for grp in L["wo_a"] for row in grp for v in row]
        gguf_tensors.extend([
            (p + "attn_norm.weight", [D], 0, pack_f32_flat(L["attn_norm"])),
            (p + "attn_sinks.weight", [n_head], 0, pack_f32_flat(L["attn_sinks"])),
            (p + "attn_q_a.weight", [D, q_lora], 0, pack_f32_flat(flat2(L["wq_a"]))),
            (p + "attn_q_a_norm.weight", [q_lora], 0, pack_f32_flat(L["attn_q_a_norm"])),
            (p + "attn_q_b.weight", [q_lora, n_head * d_kv], 0, pack_f32_flat(flat2(L["wq_b"]))),
            (p + "attn_kv.weight", [D, d_kv], 0, pack_f32_flat(flat2(L["wkv"]))),
            (p + "attn_kv_a_norm.weight", [d_kv], 0, pack_f32_flat(L["attn_kv_a_norm"])),
            (p + "attn_output_a.weight", [g_in, o_groups * o_lora], 0, pack_f32_flat(wo_a_flat)),
            (p + "attn_output_b.weight", [o_groups * o_lora, D], 0, pack_f32_flat(flat2(L["wo_b"]))),
            (p + "hc_attn_fn.weight", [HC * D, 24], 0, pack_f32_flat(flat2(L["hc_attn_fn"]))),
            (p + "hc_attn_base.weight", [24], 0, pack_f32_flat(L["hc_attn_base"])),
            (p + "hc_attn_scale.weight", [3], 0, pack_f32_flat(L["hc_attn_scale"])),
            (p + "hc_ffn_fn.weight", [HC * D, 24], 0, pack_f32_flat(flat2(L["hc_ffn_fn"]))),
            (p + "hc_ffn_base.weight", [24], 0, pack_f32_flat(L["hc_ffn_base"])),
            (p + "hc_ffn_scale.weight", [3], 0, pack_f32_flat(L["hc_ffn_scale"])),
            (p + "ffn_norm.weight", [D], 0, pack_f32_flat(L["ffn_norm"])),
            (p + "ffn_gate_inp.weight", [D, n_expert], 0, pack_f32_flat(flat2(L["ffn_gate_inp"]))),
            (p + "exp_probs_b.bias", [n_expert], 0, pack_f32_flat(L["exp_probs_b"])),
            (p + "ffn_gate_shexp.weight", [D, d_ff], 0, pack_f32_flat(flat2(L["sh_gate"]))),
            (p + "ffn_up_shexp.weight", [D, d_ff], 0, pack_f32_flat(flat2(L["sh_up"]))),
            (p + "ffn_down_shexp.weight", [d_ff, D], 0, pack_f32_flat(flat2(L["sh_down"]))),
            (p + "ffn_gate_exps.weight", [D, d_ff, n_expert], 39, g_raw),
            (p + "ffn_up_exps.weight", [D, d_ff, n_expert], 39, u_raw),
            (p + "ffn_down_exps.weight", [d_ff, D, n_expert], 39, d_raw),
        ])

    # ---- Independent Pure-Python Ground Truth (dspark.cpp: graph_dsv41 + build_dspark_markov_head) ----
    inp_g = [rms_norm_vec(matvec(fc_w, target_feats[t]), enc_norm, eps) for t in range(n_ctx)]
    ctx_kv = []
    for il in range(n_layers):
        L = layers[il]
        kv_list = []
        for t in range(n_ctx):
            kv = rms_norm_vec(matvec(L["wkv"], inp_g[t]), L["attn_kv_a_norm"], eps)
            kv = tail_rope_vec(kv, t, rope_dim, 10000.0, inverse=False)
            kv_list.append(kv)
        ctx_kv.append(kv_list)

    blk_toks = [anchor_tok] + [mask_token_id] * (block_size - 1)
    H = [[list(tok_embd[tok]) for _ in range(HC)] for tok in blk_toks]
    pre_prev = [[1.0 if c == 0 else 0.0 for c in range(HC)] for _ in range(block_size)]
    inv_sqrt_dkv = 1.0 / math.sqrt(float(d_kv))

    for il in range(n_layers):
        L = layers[il]
        # Attention sub-layer
        apre_all, apost_all, acomb_all = [], [], []
        q_all = []
        bkv_all = []
        for t in range(block_size):
            x_in = [sum(pre_prev[t][c] * H[t][c][d] for c in range(HC)) for d in range(D)]
            apre, apost, acomb = mhc_compute_mix_single(H[t], L["hc_attn_fn"], L["hc_attn_base"], L["hc_attn_scale"], eps, hc_eps, 20)
            apre_all.append(apre)
            apost_all.append(apost)
            acomb_all.append(acomb)
            xn = rms_norm_vec(x_in, L["attn_norm"], eps)
            qr = rms_norm_vec(matvec(L["wq_a"], xn), L["attn_q_a_norm"], eps)
            qf = matvec(L["wq_b"], qr)
            q_heads = [tail_rope_vec(qf[h * d_kv : (h + 1) * d_kv], n_ctx + t, rope_dim, 10000.0, inverse=False) for h in range(n_head)]
            q_all.append(q_heads)
            bkv = rms_norm_vec(matvec(L["wkv"], xn), L["attn_kv_a_norm"], eps)
            bkv = tail_rope_vec(bkv, n_ctx + t, rope_dim, 10000.0, inverse=False)
            bkv_all.append(bkv)

        all_kv = ctx_kv[il] + bkv_all  # non-causal block_uniform!
        for t in range(block_size):
            out_flat = []
            for h in range(n_head):
                qh = q_all[t][h]
                logits = [dot(qh, kv) * inv_sqrt_dkv for kv in all_kv] + [L["attn_sinks"][h]]
                m = max(logits)
                ex = [math.exp(v - m) for v in logits]
                inv_l = 1.0 / sum(ex)
                oh = [0.0] * d_kv
                for s_idx, kv in enumerate(all_kv):
                    p_s = ex[s_idx] * inv_l
                    for d in range(d_kv):
                        oh[d] += p_s * kv[d]
                oh = tail_rope_vec(oh, n_ctx + t, rope_dim, 10000.0, inverse=True)
                out_flat.extend(oh)
            oa = []
            for g in range(o_groups):
                oa.extend(matvec(L["wo_a"][g], out_flat[g * g_in : (g + 1) * g_in]))
            sub = matvec(L["wo_b"], oa)
            new_H = [[0.0] * D for _ in range(HC)]
            for j in range(HC):
                for d in range(D):
                    v = sum(acomb_all[t][i][j] * H[t][i][d] for i in range(HC))
                    new_H[j][d] = v + apost_all[t][j] * sub[d]
            H[t] = new_H
        pre_prev = apre_all

        # FFN sub-layer
        fpre_all = []
        for t in range(block_size):
            x_in = [sum(pre_prev[t][c] * H[t][c][d] for c in range(HC)) for d in range(D)]
            fpre, fpost, fcomb = mhc_compute_mix_single(H[t], L["hc_ffn_fn"], L["hc_ffn_base"], L["hc_ffn_scale"], eps, hc_eps, 20)
            fpre_all.append(fpre)
            xn = rms_norm_vec(x_in, L["ffn_norm"], eps)
            sub = matvec(L["sh_down"], asym_swiglu_vec(matvec(L["sh_gate"], xn), matvec(L["sh_up"], xn)))
            rlog = matvec(L["ffn_gate_inp"], xn)
            rscores = [math.sqrt(max(z, 0.0) + math.log1p(math.exp(-abs(z)))) for z in rlog]
            rbiased = [rscores[e] + L["exp_probs_b"][e] for e in range(n_expert)]
            top_e = sorted(range(n_expert), key=lambda e: (-rbiased[e], e))[:expert_used]
            wsum = sum(rscores[e] for e in top_e) + 1e-20
            for e in top_e:
                wt = 1.5 * rscores[e] / wsum
                eo = matvec(L["ex_down"][e], asym_swiglu_vec(matvec(L["ex_gate"][e], xn), matvec(L["ex_up"][e], xn)))
                for d in range(D):
                    sub[d] += wt * eo[d]
            new_H = [[0.0] * D for _ in range(HC)]
            for j in range(HC):
                for d in range(D):
                    v = sum(fcomb[i][j] * H[t][i][d] for i in range(HC))
                    new_H[j][d] = v + fpost[j] * sub[d]
            H[t] = new_H
        pre_prev = fpre_all

    # Terminal collapse -> un-normed conf_inp -> output_norm -> shared output.weight
    conf_inp = [[sum(pre_prev[t][c] * H[t][c][d] for c in range(HC)) for d in range(D)] for t in range(block_size)]
    base_logits = [matvec(output_w, rms_norm_vec(conf_inp[t], out_norm, eps)) for t in range(block_size)]

    # Sequential Markov + Confidence head
    ref_logits: list[list[float]] = []
    ref_toks: list[int] = []
    ref_confs: list[float] = []
    prev = anchor_tok
    for i in range(block_size):
        w1p = markov_w1[prev]
        c_val = 1.0 / (1.0 + math.exp(-dot(conf_proj, conf_inp[i] + w1p)))
        bias = matvec(markov_w2, w1p)
        li = [a + b for a, b in zip(base_logits[i], bias)]
        ref_logits.append(li)
        tok = max(range(vocab), key=lambda v: (li[v], -v))
        ref_toks.append(tok)
        ref_confs.append(c_val)
        prev = tok

    sorted_c = sorted(ref_confs)
    p_min = 0.5 * (sorted_c[1] + sorted_c[2])
    ref_trunc = []
    for tok, c_val in zip(ref_toks, ref_confs):
        if c_val < p_min:
            break
        ref_trunc.append(tok)

    with tempfile.TemporaryDirectory(prefix="ds4_dspark_math_") as td:
        td_p = pathlib.Path(td)
        kvs = [
            ("general.alignment", 4, struct.pack("<I", 32)),
            ("dflash.block_count", 4, struct.pack("<I", n_layers)),
            ("dflash.block_size", 4, struct.pack("<I", block_size)),
            ("dflash.embedding_length", 4, struct.pack("<I", D)),
            ("dflash.hyper_connection.count", 4, struct.pack("<I", HC)),
            ("dflash.hyper_connection.sinkhorn_iterations", 4, struct.pack("<I", 20)),
            ("dflash.hyper_connection.epsilon", 6, struct.pack("<f", hc_eps)),
            ("dflash.attention.head_count", 4, struct.pack("<I", n_head)),
            ("dflash.attention.key_length", 4, struct.pack("<I", d_kv)),
            ("dflash.attention.q_lora_rank", 4, struct.pack("<I", q_lora)),
            ("dflash.attention.output_group_count", 4, struct.pack("<I", o_groups)),
            ("dflash.attention.output_lora_rank", 4, struct.pack("<I", o_lora)),
            ("dflash.attention.sliding_window", 4, struct.pack("<I", swa_window)),
            ("dflash.attention.layer_norm_rms_epsilon", 6, struct.pack("<f", eps)),
            ("dflash.expert_count", 4, struct.pack("<I", n_expert)),
            ("dflash.expert_used_count", 4, struct.pack("<I", expert_used)),
            ("dflash.expert_feed_forward_length", 4, struct.pack("<I", d_ff)),
            ("dflash.expert_weights_scale", 6, struct.pack("<f", 1.5)),
            ("dflash.rope.dimension_count", 4, struct.pack("<I", rope_dim)),
            ("dflash.rope.freq_base", 6, struct.pack("<f", 10000.0)),
            ("dflash.sample_from_anchor", 7, struct.pack("<B", 1)),
            ("dflash.has_confidence_head", 7, struct.pack("<B", 1)),
            ("tokenizer.ggml.mask_token_id", 4, struct.pack("<I", mask_token_id)),
            ("dflash.target_layers", 9, struct.pack("<IQ3I", 4, 3, 37, 38, 39)),
            ("dflash.swiglu_clamp_exp", 9, struct.pack("<IQ3f", 6, 3, 10.0, 10.0, 10.0)),
        ]
        write_gguf_v3(td_p / "dspark_synth.gguf", kvs, gguf_tensors)
        (td_p / "tok_embd.bin").write_bytes(pack_f32_flat(flat2(tok_embd)))
        (td_p / "output_weight.bin").write_bytes(pack_f32_flat(flat2(output_w)))
        (td_p / "target_feats.bin").write_bytes(pack_f32_flat(flat2(target_feats)))
        (td_p / "meta.txt").write_text(f"{vocab} {D} {n_ctx} {block_size} {anchor_tok} {p_min:.8f}\n", encoding="utf-8")

        r = subprocess.run([str(bin_path), "--dspark-verify", str(td_p)], capture_output=True, text=True, env=_run_env(), timeout=120)
        assert r.returncode == 0, f"archi_mxfp4_test --dspark-verify failed:\n{r.stdout}\n{r.stderr}"

        got = json.loads((td_p / "got_result.json").read_text(encoding="utf-8"))
        raw_l = (td_p / "got_logits.bin").read_bytes()
        got_flat = list(struct.unpack(f"<{block_size * vocab}f", raw_l))
        ref_flat = flat2(ref_logits)

        diff2 = sum((a - b) ** 2 for a, b in zip(got_flat, ref_flat))
        ref2 = sum(b * b for b in ref_flat) + 1e-30
        rel_l2 = math.sqrt(diff2 / ref2)
        max_conf_err = max(abs(a - b) for a, b in zip(got["confs_full"], ref_confs))

        assert rel_l2 <= 1e-5, f"DSpark biased logits rel_l2={rel_l2:.3e} > 1e-5"
        assert max_conf_err <= 1e-5, f"DSpark conf max_err={max_conf_err:.3e} > 1e-5"
        assert got["draft_toks_full"] == ref_toks, f"draft_toks mismatch: got={got['draft_toks_full']} ref={ref_toks}"
        assert got["draft_toks_trunc"] == ref_trunc, f"trunc mismatch: got={got['draft_toks_trunc']} ref={ref_trunc}"
