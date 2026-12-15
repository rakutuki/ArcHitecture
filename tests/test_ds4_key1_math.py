# Origin: own (ArcHitecture)
# SPDX-License-Identifier: MIT
"""Gate DS2-0 Key 1: Pure Python standard-library independent formula reference vs C++ archi_ds4_math_test.

Zero external Python dependencies (no numpy required). Independently recomputes the full 6-layer shrunk model
(all 6 patterns P1..P6: L00..L05) from the dumped F32 weights using official P0-1..P0-9 formulas in FP64 and asserts:
  max_abs_err <= 1e-5 and cosine_similarity >= 0.999999 at EVERY layer tap and final logits.
"""
from __future__ import annotations

import math
import os
import pathlib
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


def _find_math_test_bin() -> pathlib.Path | None:
    for cand in (
        REPO / "build" / "archi_ds4_math_test.exe",
        REPO / "build" / "archi_ds4_math_test",
        REPO / "build-e12-verify" / "archi_ds4_math_test.exe",
    ):
        if cand.is_file():
            return cand
    return None


def _load_f32_flat(path: pathlib.Path) -> list[float]:
    raw = path.read_bytes()
    n = len(raw) // 4
    return list(struct.unpack(f"<{n}f", raw))


def _load_2d(path: pathlib.Path, rows: int, cols: int) -> list[list[float]]:
    flat = _load_f32_flat(path)
    assert len(flat) == rows * cols
    return [flat[r * cols : (r + 1) * cols] for r in range(rows)]


def _dot(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def _matvec(W: list[list[float]], x: list[float]) -> list[float]:
    return [_dot(row, x) for row in W]


def _rms_norm(x: list[float], w: list[float] | None, eps: float = 1e-20) -> list[float]:
    ms = sum(v * v for v in x) / len(x)
    inv = 1.0 / math.sqrt(ms + eps)
    if w is None:
        return [v * inv for v in x]
    return [v * inv * wi for v, wi in zip(x, w)]


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def _build_inv_freq(rope_dim: int, base: float, use_yarn: bool, factor: float = 16.0,
                    orig_ctx: float = 64.0, beta_fast: float = 32.0, beta_slow: float = 1.0) -> list[float]:
    n_pairs = rope_dim // 2
    low = max(0.0, math.floor(rope_dim * math.log(orig_ctx / (beta_fast * 2.0 * math.pi)) / (2.0 * math.log(base))))
    high = min(float(n_pairs - 1), math.ceil(rope_dim * math.log(orig_ctx / (beta_slow * 2.0 * math.pi)) / (2.0 * math.log(base))))
    denom = max(0.001, high - low)
    out = []
    for k in range(n_pairs):
        extrap = 1.0 / (base ** (2.0 * k / rope_dim))
        if not use_yarn:
            out.append(extrap)
        else:
            y = min(1.0, max(0.0, (k - low) / denom))
            ramp = 1.0 - y
            out.append((extrap / factor) * (1.0 - ramp) + extrap * ramp)
    return out


def _rope_tail(v: list[float], pos: int, inv_freq: list[float], rope_dim: int, inverse: bool = False) -> list[float]:
    out = list(v)
    off = len(out) - rope_dim
    for k, freq in enumerate(inv_freq):
        theta = float(pos) * freq
        c = math.cos(theta)
        s = -math.sin(theta) if inverse else math.sin(theta)
        x0, x1 = out[off + 2 * k], out[off + 2 * k + 1]
        out[off + 2 * k] = x0 * c - x1 * s
        out[off + 2 * k + 1] = x0 * s + x1 * c
    return out


def _hc_mix(H_t: list[list[float]], fn: list[list[float]], base: list[float], scale: list[float],
            eps: float = 1e-20, hc_eps: float = 1e-6, iters: int = 20):
    flat = [v for s in H_t for v in s]
    xn = _rms_norm(flat, None, eps)
    m = _matvec(fn, xn)
    pre = [_sigmoid(m[c] * scale[0] + base[c]) + hc_eps for c in range(4)]
    post = [2.0 * _sigmoid(m[4 + c] * scale[1] + base[4 + c]) for c in range(4)]
    C = [[0.0] * 4 for _ in range(4)]
    for i in range(4):
        raw = [m[8 + i * 4 + j] * scale[2] + base[8 + i * 4 + j] for j in range(4)]
        mx = max(raw)
        ex = [math.exp(v - mx) for v in raw]
        s = sum(ex)
        for j in range(4):
            C[i][j] = ex[j] / s + hc_eps
    for j in range(4):
        cs = sum(C[i][j] for i in range(4)) + hc_eps
        for i in range(4):
            C[i][j] /= cs
    for _ in range(1, iters):
        for i in range(4):
            rs = sum(C[i][j] for j in range(4)) + hc_eps
            for j in range(4):
                C[i][j] /= rs
        for j in range(4):
            cs = sum(C[i][j] for i in range(4)) + hc_eps
            for i in range(4):
                C[i][j] /= cs
    return pre, post, C


def _swiglu_asym(g: float, u: float, lim: float = 10.0) -> float:
    gc = min(g, lim)
    uc = max(-lim, min(lim, u))
    return (gc * _sigmoid(gc)) * uc


def _compare_vecs(ref: list[float], got: list[float]) -> tuple[float, float]:
    assert len(ref) == len(got)
    max_abs = max(abs(a - b) for a, b in zip(ref, got))
    dot = sum(a * b for a, b in zip(ref, got))
    nr = math.sqrt(sum(a * a for a in ref))
    ng = math.sqrt(sum(b * b for b in got))
    cos = dot / (nr * ng) if nr > 0.0 and ng > 0.0 else 1.0
    return max_abs, cos


def test_ds4_key1_shrunk_6pattern_matches_official_formulas():
    exe = _find_math_test_bin()
    if exe is None:
        pytest.skip("archi_ds4_math_test binary not built yet")

    with tempfile.TemporaryDirectory(prefix="ds4_key1_") as td:
        d = pathlib.Path(td)
        res = subprocess.run([str(exe), "--dump-key1", str(d)], capture_output=True, text=True, timeout=60, env=_run_env())
        assert res.returncode == 0, f"archi_ds4_math_test failed:\n{res.stdout}\n{res.stderr}"

        T, D, HC, V = 9, 16, 4, 24
        n_head, d_kv, q_rank = 4, 8, 8
        out_groups, out_rank = 2, 6
        swa, rope_dim = 4, 4
        idx_h, idx_d, idx_k = 2, 8, 3
        cand_src, blk_sz, top_blks = 4, 2, 3
        n_exp, exp_used, d_ff = 6, 2, 12
        ple_in = 12
        tokens = [3, 7, 11, 2, 19, 5, 13, 8, 21]
        is_dead = [0, 0, 1, 0, 0, 0, 0, 0, 0]
        ratios = [0, 0, 2, 2, 1, 1]
        kv_srcs = {2, 4}
        idx_srcs = {2, 4, 5}
        ple_map = {1: 0, 3: 1}

        inv_r0 = _build_inv_freq(rope_dim, 10000.0, False)
        inv_comp = _build_inv_freq(rope_dim, 160000.0, True)

        tok_embd = _load_2d(d / "token_embd.bin", V, D)
        out_norm = _load_f32_flat(d / "output_norm.bin")
        out_w = _load_2d(d / "output_w.bin", V, D)
        engram_raw = [_load_2d(d / f"engram_raw_{i}.bin", T, ple_in) for i in range(2)]

        H = [[list(tok_embd[tok]) for _ in range(HC)] for tok in tokens]
        pre_prev = [[1.0, 0.0, 0.0, 0.0] for _ in range(T)]  # P0-5 copy-0 for L00 Attn

        cur_comp_kv: list[list[float]] = []
        cur_idx_k: list[list[float]] = []
        cur_active: list[list[int]] = [[] for _ in range(T)]
        cand_blks: list[list[int]] = [[] for _ in range(T)]

        for L in range(6):
            p = f"L{L}_"
            r = ratios[L]
            inv_f = inv_r0 if r == 0 else inv_comp

            # P0-6 Engram at layer start (before hc_attn)
            if L in ple_map:
                ekw = _load_2d(d / f"{p}engram_kv.bin", (HC + 1) * D, ple_in)
                egate = _load_2d(d / f"{p}engram_gate.bin", HC, D)
                for t in range(T):
                    if is_dead[t]:
                        continue
                    kv_all = _matvec(ekw, engram_raw[ple_map[L]][t])
                    val = kv_all[HC * D :]
                    for c in range(HC):
                        key_c = kv_all[c * D : (c + 1) * D]
                        xh = _rms_norm(H[t][c], None)
                        kh = _rms_norm(key_c, None)
                        dot = sum(a * b * g for a, b, g in zip(xh, kh, egate[c])) / math.sqrt(D)
                        gate = _sigmoid(math.copysign(math.sqrt(max(abs(dot), 1e-6)), dot))
                        H[t][c] = [h_i + gate * v_i for h_i, v_i in zip(H[t][c], val)]

            # Attention mHC collapse + mix
            x_in = [[sum(pre_prev[t][c] * H[t][c][k] for c in range(HC)) for k in range(D)] for t in range(T)]
            fn_a = _load_2d(d / f"{p}hc_attn_fn.bin", 24, HC * D)
            base_a = _load_f32_flat(d / f"{p}hc_attn_base.bin")
            sc_a = _load_f32_flat(d / f"{p}hc_attn_scale.bin")
            amix = [_hc_mix(H[t], fn_a, base_a, sc_a) for t in range(T)]

            anorm = _load_f32_flat(d / f"{p}attn_norm.bin")
            h_n = [_rms_norm(x_in[t], anorm) for t in range(T)]

            w_qa = _load_2d(d / f"{p}attn_q_a.bin", q_rank, D)
            w_qan = _load_f32_flat(d / f"{p}attn_q_a_norm.bin")
            qan = [_rms_norm(_matvec(w_qa, h_n[t]), w_qan) for t in range(T)]

            w_kv = _load_2d(d / f"{p}attn_kv.bin", d_kv, D)
            w_kvn = _load_f32_flat(d / f"{p}attn_kv_a_norm.bin")
            swa_kv = [_rope_tail(_rms_norm(_matvec(w_kv, h_n[t]), w_kvn), t, inv_f, rope_dim, False) for t in range(T)]

            if L in kv_srcs:
                n_ent = T // r
                w_ckv = _load_2d(d / f"{p}comp_kv.bin", d_kv, D)
                w_cn = _load_f32_flat(d / f"{p}comp_norm.bin")
                ckv = [_matvec(w_ckv, h_n[t]) for t in range(T)]
                clat = []
                if r == 2:
                    w_cg = _load_2d(d / f"{p}comp_gate.bin", d_kv, D)
                    cg = [_matvec(w_cg, h_n[t]) for t in range(T)]
                    for j in range(n_ent):
                        merged = []
                        for k in range(d_kv):
                            g0, g1 = cg[2 * j][k], cg[2 * j + 1][k]
                            mx = max(g0, g1)
                            e0, e1 = math.exp(g0 - mx), math.exp(g1 - mx)
                            merged.append((e0 * ckv[2 * j][k] + e1 * ckv[2 * j + 1][k]) / (e0 + e1))
                        clat.append(_rms_norm(merged, w_cn))
                else:
                    for j in range(n_ent):
                        clat.append(_rms_norm(ckv[j], w_cn))

                w_ik = _load_2d(d / f"{p}idx_k.bin", idx_d, d_kv)
                w_ikn = _load_f32_flat(d / f"{p}idx_k_norm.bin")
                cur_idx_k = [
                    _rope_tail(_rms_norm(_matvec(w_ik, clat[j]), w_ikn), j * r, inv_f, rope_dim, False)
                    for j in range(n_ent)
                ]
                cur_comp_kv = [_rope_tail(clat[j], j * r, inv_f, rope_dim, False) for j in range(n_ent)]

            if L in idx_srcs:
                w_iqb = _load_2d(d / f"{p}idx_q_b.bin", idx_h * idx_d, q_rank)
                w_ip = _load_2d(d / f"{p}idx_proj.bin", idx_h, D)
                ps_f = 1.0 / math.sqrt(idx_h * idx_d)
                for t in range(T):
                    iq_flat = _matvec(w_iqb, qan[t])
                    iq_t = [
                        _rope_tail(iq_flat[ih * idx_d : (ih + 1) * idx_d], t, inv_f, rope_dim, False)
                        for ih in range(idx_h)
                    ]
                    iw_t = [v * ps_f for v in _matvec(w_ip, h_n[t])]
                    n_vis = (t + 1) // r
                    if n_vis <= 0:
                        cur_active[t] = []
                        continue
                    scores = [
                        sum(max(0.0, _dot(iq_t[ih], cur_idx_k[j])) * iw_t[ih] for ih in range(idx_h))
                        for j in range(n_vis)
                    ]
                    n_blks = (n_vis + blk_sz - 1) // blk_sz
                    if L == cand_src and n_blks > top_blks:
                        bscores = []
                        for b in range(n_blks):
                            bm = max(scores[b * blk_sz : min(n_vis, (b + 1) * blk_sz)])
                            if b == n_blks - 1:
                                bm += 1e30  # P0-1 latest-block Pin
                            bscores.append((-bm, b))
                        bscores.sort()
                        cand_blks[t] = [b for _, b in bscores[:top_blks]]
                        cands = [j for b in cand_blks[t] for j in range(b * blk_sz, min(n_vis, (b + 1) * blk_sz))]
                        cands.sort(key=lambda j: (-scores[j], j))
                        cur_active[t] = cands[:idx_k]
                    elif L > cand_src and cand_blks[t]:
                        cands = [j for b in cand_blks[t] for j in range(b * blk_sz, min(n_vis, (b + 1) * blk_sz))]
                        cands.sort(key=lambda j: (-scores[j], j))
                        cur_active[t] = cands[:idx_k]
                    elif n_vis <= idx_k:
                        cur_active[t] = list(range(n_vis))
                    else:
                        cands = list(range(n_vis))
                        cands.sort(key=lambda j: (-scores[j], j))
                        cur_active[t] = cands[:idx_k]

            w_qb = _load_2d(d / f"{p}attn_q_b.bin", n_head * d_kv, q_rank)
            sinks = _load_f32_flat(d / f"{p}attn_sinks.bin")
            group_in = (n_head * d_kv) // out_groups
            w_oa = _load_2d(d / f"{p}attn_output_a.bin", out_groups * out_rank, group_in)
            w_ob = _load_2d(d / f"{p}attn_output_b.bin", D, out_groups * out_rank)
            scale_a = 1.0 / math.sqrt(d_kv)

            for t in range(T):
                q_flat = _matvec(w_qb, qan[t])
                kvs = [swa_kv[s] for s in range(max(0, t - swa + 1), t + 1)]
                if r > 0 and cur_comp_kv:
                    for j in cur_active[t]:
                        kvs.append(cur_comp_kv[j])
                o_flat: list[float] = []
                for h_i in range(n_head):
                    qh = _rope_tail(q_flat[h_i * d_kv : (h_i + 1) * d_kv], t, inv_f, rope_dim, False)
                    logits_a = [_dot(qh, kv) * scale_a for kv in kvs] + [sinks[h_i]]
                    mx = max(logits_a)
                    ex = [math.exp(v - mx) for v in logits_a]
                    inv_l = 1.0 / sum(ex)
                    oh = [0.0] * d_kv
                    for w_j, kv in zip(ex[:-1], kvs):
                        w_norm = w_j * inv_l
                        for k in range(d_kv):
                            oh[k] += w_norm * kv[k]
                    o_flat.extend(_rope_tail(oh, t, inv_f, rope_dim, inverse=True))  # P0-7 De-RoPE
                # P0-9 8-Group block-diagonal output LoRA
                oa = []
                for g in range(out_groups):
                    o_g = o_flat[g * group_in : (g + 1) * group_in]
                    oa.extend(_matvec(w_oa[g * out_rank : (g + 1) * out_rank], o_g))
                sub_t = _matvec(w_ob, oa)
                pre, post, C = amix[t]
                H_new = [
                    [sum(C[j][i] * H[t][j][k] for j in range(HC)) + post[i] * sub_t[k] for k in range(D)]
                    for i in range(HC)
                ]
                H[t] = H_new
                pre_prev[t] = pre

            # FFN
            x_in = [[sum(pre_prev[t][c] * H[t][c][k] for c in range(HC)) for k in range(D)] for t in range(T)]
            fn_f = _load_2d(d / f"{p}hc_ffn_fn.bin", 24, HC * D)
            base_f = _load_f32_flat(d / f"{p}hc_ffn_base.bin")
            sc_f = _load_f32_flat(d / f"{p}hc_ffn_scale.bin")
            fmix = [_hc_mix(H[t], fn_f, base_f, sc_f) for t in range(T)]
            fnorm = _load_f32_flat(d / f"{p}ffn_norm.bin")
            h_n = [_rms_norm(x_in[t], fnorm) for t in range(T)]

            w_sg = _load_2d(d / f"{p}gate_shexp.bin", d_ff, D)
            w_su = _load_2d(d / f"{p}up_shexp.bin", d_ff, D)
            w_sd = _load_2d(d / f"{p}down_shexp.bin", D, d_ff)
            w_r = _load_2d(d / f"{p}ffn_gate_inp.bin", n_exp, D)
            b_txt = _load_f32_flat(d / f"{p}exp_probs_b.bin")
            b_vl = _load_f32_flat(d / f"{p}exp_probs_b_vl.bin")
            eg_flat = _load_f32_flat(d / f"{p}exp_gate.bin")
            eu_flat = _load_f32_flat(d / f"{p}exp_up.bin")
            ed_flat = _load_f32_flat(d / f"{p}exp_down.bin")

            def _exp_mat(flat: list[float], e: int, rows: int, cols: int) -> list[list[float]]:
                base_o = e * rows * cols
                return [flat[base_o + r_i * cols : base_o + (r_i + 1) * cols] for r_i in range(rows)]

            for t in range(T):
                sg = _matvec(w_sg, h_n[t])
                su = _matvec(w_su, h_n[t])
                sub_t = _matvec(w_sd, [_swiglu_asym(g_v, u_v) for g_v, u_v in zip(sg, su)])

                rlog = _matvec(w_r, h_n[t])
                scores = [math.sqrt(max(z, 0.0) + math.log1p(math.exp(-abs(z)))) for z in rlog]
                bias = b_vl if is_dead[t] else b_txt
                order = sorted(range(n_exp), key=lambda e: (-(scores[e] + bias[e]), e))[:exp_used]
                s_sum = sum(scores[e] for e in order) + 1e-20
                for e in order:
                    w_e = 1.5 * scores[e] / s_sum
                    eg = _matvec(_exp_mat(eg_flat, e, d_ff, D), h_n[t])
                    eu = _matvec(_exp_mat(eu_flat, e, d_ff, D), h_n[t])
                    eo = _matvec(_exp_mat(ed_flat, e, D, d_ff), [_swiglu_asym(g_v, u_v) for g_v, u_v in zip(eg, eu)])
                    sub_t = [s_v + w_e * e_v for s_v, e_v in zip(sub_t, eo)]

                pre, post, C = fmix[t]
                H_new = [
                    [sum(C[j][i] * H[t][j][k] for j in range(HC)) + post[i] * sub_t[k] for k in range(D)]
                    for i in range(HC)
                ]
                H[t] = H_new
                pre_prev[t] = pre

            cpp_H = _load_f32_flat(d / f"{p}H.bin")
            ref_H = [v for t_row in H for s_row in t_row for v in s_row]
            max_abs, cos = _compare_vecs(ref_H, cpp_H)
            assert max_abs <= 1e-5, f"L{L} max_abs={max_abs}"
            assert cos >= 0.999999, f"L{L} cos={cos}"

        final_col = [[sum(pre_prev[t][c] * H[t][c][k] for c in range(HC)) for k in range(D)] for t in range(T)]
        final_logits = [_matvec(out_w, _rms_norm(final_col[t], out_norm)) for t in range(T)]
        cpp_col = _load_f32_flat(d / "final_collapsed.bin")
        cpp_log = _load_f32_flat(d / "final_logits.bin")
        ma_c, cos_c = _compare_vecs([v for row in final_col for v in row], cpp_col)
        ma_l, cos_l = _compare_vecs([v for row in final_logits for v in row], cpp_log)
        assert ma_c <= 1e-5 and cos_c >= 0.999999, f"collapse ma={ma_c} cos={cos_c}"
        assert ma_l <= 1e-5 and cos_l >= 0.999999, f"logits ma={ma_l} cos={cos_l}"
