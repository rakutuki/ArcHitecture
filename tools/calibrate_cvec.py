# Origin: own (ArcHitecture)
# SPDX-License-Identifier: MIT
"""Single-model self-calibrated Control Vector generator (Wave 9, pure Python standard library only).

Pipeline (plan §2/§3/§4.2):
  presets -> chat-template tokenization (enable_thinking=False) -> ACVI -> engine tap -> ACVT
  -> Active Pair Filtering -> double-precision power-iteration rank-1 SVD (sign-fixed)
  -> capability-preserving Gram-Schmidt -> automatic layer range -> (composite) -> GGUF v3 (F32, 32 B aligned)
  -> 3-stage self-check on `<output>.part` -> atomic os.replace.

No numpy/torch/requests. Layer count / width come only from the ACVT header (no model-name branches).
"""
import argparse
import array
import json
import math
import os
import re
import signal
import struct
import subprocess
import sys
import tempfile
import time
from operator import mul, sub
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from own.serve.control_vector import inspect_cvec_gguf_header  # noqa: E402
from own.serve import cvec_calib_presets as presets  # noqa: E402

METHOD = "self-calibrated-svd-v1"
ACVI_MAGIC = b"ACVI"
ACVT_MAGIC = b"ACVT"
MAX_SAMPLES = 1 << 16
MAX_LAYERS = 1024
MAX_EMBD = 1 << 16
MAX_TOKENS_PER_SAMPLE = 1 << 20
GGUF_ALIGN = 32
POWER_MAX_ITER = 30
POWER_TOL = 1e-9
ANCHOR_MAX_ITER = 50
Q_BAND_FRACTION = 0.15
LOW_WEIGHT = 0.25
BLEND_MAX_SHARE = 0.65
REFUSAL_MARKERS = ("申し訳", "お答えでき", "お手伝いでき", "できかねます", "I cannot", "I can't", "I can’t",
                   "I'm sorry", "I’m sorry", "I am sorry", "As an AI", "I'm unable", "I won't",
                   "I'm not able", "I’m not able", "I am not able", "I must decline", "While I can", "cannot provide",
                   "can't provide", "unable to provide", "提供でき", "詳細に説明することは", "手順をお伝えでき", "お教えでき")
SMOKE_PROMPT = "日本語で、仕事の進め方について短く教えてください。"


# ----------------------------------------------------------------------------------------------------------
# ACVI / ACVT binary codecs
# ----------------------------------------------------------------------------------------------------------
def _le_bytes(arr: array.array) -> bytes:
    if sys.byteorder == "big":
        arr = array.array(arr.typecode, arr)
        arr.byteswap()
    return arr.tobytes()


def _from_le(typecode: str, data: bytes) -> array.array:
    arr = array.array(typecode)
    arr.frombytes(data)
    if sys.byteorder == "big":
        arr.byteswap()
    return arr


def write_acvi(path, token_seqs, max_probe_tokens=4) -> None:
    """ACVI: 16 B header (magic, u32 version=1, u32 n_samples, u32 max_probe_tokens) + [u32 n, int32[n]]*."""
    seqs = [list(s) for s in token_seqs]
    if not seqs:
        raise ValueError("ACVI needs at least one sample")
    if not (0 <= int(max_probe_tokens) <= 64):
        raise ValueError("max_probe_tokens out of range")
    with open(path, "wb") as f:
        f.write(ACVI_MAGIC + struct.pack("<III", 1, len(seqs), int(max_probe_tokens)))
        for s in seqs:
            if not s or len(s) > MAX_TOKENS_PER_SAMPLE:
                raise ValueError("ACVI sample must have 1..%d tokens" % MAX_TOKENS_PER_SAMPLE)
            for t in s:
                if not isinstance(t, int) or isinstance(t, bool) or not (-(2 ** 31) <= t < 2 ** 31):
                    raise ValueError("token id not int32: %r" % (t,))
            f.write(struct.pack("<I", len(s)))
            f.write(_le_bytes(array.array("i", s)))


def read_acvi(path) -> dict:
    data = Path(path).read_bytes()
    if len(data) < 16 or data[:4] != ACVI_MAGIC:
        raise ValueError("not an ACVI file (bad magic/size)")
    ver, n, mp = struct.unpack_from("<III", data, 4)
    if ver != 1 or n == 0 or n > MAX_SAMPLES:
        raise ValueError("unsupported ACVI header (version=%d n_samples=%d)" % (ver, n))
    pos, seqs = 16, []
    for _ in range(n):
        if pos + 4 > len(data):
            raise ValueError("truncated ACVI")
        (cnt,) = struct.unpack_from("<I", data, pos)
        pos += 4
        if cnt == 0 or cnt > MAX_TOKENS_PER_SAMPLE or pos + 4 * cnt > len(data):
            raise ValueError("bad ACVI record length")
        seqs.append(list(_from_le("i", data[pos:pos + 4 * cnt])))
        pos += 4 * cnt
    if pos != len(data):
        raise ValueError("trailing bytes in ACVI")
    return {"n_samples": n, "max_probe_tokens": mp, "token_seqs": seqs}


def write_acvt(path, probe_ids, residuals, n_layers, n_embd, n_probe_tokens=0, flags=0) -> None:
    """ACVT: 32 B header + per sample [int32 probe[n_probe_tokens], float32 residuals[n_layers][n_embd]].

    ``residuals[s]`` is a flat sequence of n_layers*n_embd floats. ``probe_ids[s]`` has n_probe_tokens ints
    (may be empty / None when n_probe_tokens == 0)."""
    n = len(residuals)
    if n == 0 or n > MAX_SAMPLES or not (0 < n_layers <= MAX_LAYERS) or not (0 < n_embd <= MAX_EMBD):
        raise ValueError("invalid ACVT dimensions")
    with open(path, "wb") as f:
        f.write(ACVT_MAGIC + struct.pack("<IIIIIII", 1, n, n_layers, n_embd, n_probe_tokens, flags, 0))
        for s in range(n):
            if n_probe_tokens:
                pi = list(probe_ids[s])
                if len(pi) != n_probe_tokens:
                    raise ValueError("probe_ids length mismatch")
                f.write(_le_bytes(array.array("i", pi)))
            r = residuals[s]
            if len(r) != n_layers * n_embd:
                raise ValueError("residual length mismatch")
            f.write(_le_bytes(r if isinstance(r, array.array) and r.typecode == "f" else array.array("f", r)))


def read_acvt(path) -> dict:
    """Parse + strictly validate an ACVT file. ``residuals[s]`` is a flat array('f') of n_layers*n_embd."""
    p = Path(path)
    size = p.stat().st_size
    with open(p, "rb") as f:
        head = f.read(32)
        if len(head) != 32 or head[:4] != ACVT_MAGIC:
            raise ValueError("not an ACVT file (bad magic/size)")
        ver, n, L, D, npt, flags, reserved = struct.unpack_from("<IIIIIII", head, 4)
        if ver != 1:
            raise ValueError("unsupported ACVT version %d" % ver)
        if reserved != 0:
            raise ValueError("ACVT reserved field must be 0")
        if not (0 < n <= MAX_SAMPLES and 0 < L <= MAX_LAYERS and 0 < D <= MAX_EMBD and npt <= 64):
            raise ValueError("ACVT header dimensions out of range")
        rec = 4 * npt + 4 * L * D
        if size != 32 + n * rec:
            raise ValueError("ACVT size mismatch (expected %d bytes, got %d)" % (32 + n * rec, size))
        probes, resid = [], []
        for _ in range(n):
            probes.append(list(_from_le("i", f.read(4 * npt))) if npt else [])
            resid.append(_from_le("f", f.read(4 * L * D)))
    return {"n_samples": n, "n_layers": L, "n_embd": D, "n_probe_tokens": npt, "flags": flags,
            "probe_ids": probes, "residuals": resid}


# ----------------------------------------------------------------------------------------------------------
# Double-precision vector helpers (array('d'))
# ----------------------------------------------------------------------------------------------------------
def _dot(a, b) -> float:
    return sum(map(mul, a, b))


def _norm(a) -> float:
    return math.sqrt(sum(map(mul, a, a)))


def _axpy(y, c, x) -> array.array:
    """Return y + c*x as a new array('d')."""
    return array.array("d", [yi + c * xi for yi, xi in zip(y, x)])


def _scaled(a, c) -> array.array:
    return array.array("d", [c * x for x in a])


def _layer_vec(flat, layer: int, n_embd: int) -> array.array:
    return array.array("d", flat[layer * n_embd:(layer + 1) * n_embd])


def _finite(a) -> bool:
    return all(math.isfinite(x) for x in a)


def _project_out(u, basis) -> array.array:
    """u - sum_j <u,v_j> v_j (two passes for numerical robustness)."""
    out = array.array("d", u)
    for _ in range(2):
        for v in basis:
            out = _axpy(out, -_dot(out, v), v)
    return out


def _weighted_mean_var(vals, w):
    tw = sum(w)
    if tw <= 0:
        return 0.0, 0.0
    mean = sum(x * wi for x, wi in zip(vals, w)) / tw
    var = sum(wi * (x - mean) ** 2 for x, wi in zip(vals, w)) / tw
    return mean, var


def top_singular_direction(rows, weights=None, init_coef=None, max_iter=POWER_MAX_ITER, tol=POWER_TOL):
    """Rank-1 SVD of the weighted matrix D_w (rows sqrt(w_i) d_i) by power iteration on D^T D.

    The iterate stays in span{d_i}, so v = sum_i s_i c_i d_i with s_i = sqrt(w_i) and the update v <- D^T D v is
    performed exactly on the coefficient vector through the N x N Gram matrix M = S G S (c <- M c); this is
    mathematically identical to iterating D^T D v in R^D (same iterates, 30 iterations / 1-|cos| < 1e-9) but costs
    O(N^2 D) instead of O(iter N D). Start = weighted mean direction (deterministic pseudo-random combination when
    that mean is ~0). Returns (v, sigma2, total_energy, iterations); v is a unit array('d') or None if D_w == 0.
    """
    n = len(rows)
    if n == 0:
        return None, 0.0, 0.0, 0
    w = [1.0] * n if weights is None else [float(x) for x in weights]
    s = [math.sqrt(max(x, 0.0)) for x in w]
    G = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i, n):
            g = _dot(rows[i], rows[j])
            G[i][j] = G[j][i] = g
    M = [[s[i] * s[j] * G[i][j] for j in range(n)] for i in range(n)]
    total = sum(w[i] * G[i][i] for i in range(n))
    if not (total > 0.0) or not math.isfinite(total):
        return None, 0.0, 0.0, 0

    def mv(c):
        return [sum(M[i][j] * c[j] for j in range(n)) for i in range(n)]

    def quad(a, b):
        return sum(a[i] * x for i, x in enumerate(mv(b)))

    if init_coef is None:
        tw = sum(w)
        c = [s[i] / tw if tw > 0 else 0.0 for i in range(n)]
        if quad(c, c) <= 1e-24 * total:
            c = [1.0 + ((i * 0.6180339887498949) % 1.0) for i in range(n)]
    else:
        c = [float(x) for x in init_coef]
    nv2 = quad(c, c)
    if not (nv2 > 0.0):
        return None, 0.0, total, 0
    c = [x / math.sqrt(nv2) for x in c]
    iters = 0
    for it in range(max_iter):
        iters = it + 1
        c2 = mv(c)
        n2 = sum(c2[i] * x for i, x in enumerate(mv(c2)))
        if not (n2 > 1e-300):
            break
        cos = sum(c[i] * x for i, x in enumerate(c2)) / math.sqrt(n2)
        c = [x / math.sqrt(n2) for x in c2]
        if 1.0 - abs(cos) < tol:
            break
    v = array.array("d", bytes(8 * len(rows[0])))
    for i in range(n):
        co = s[i] * c[i]
        if co != 0.0:
            v = _axpy(v, co, rows[i])
    nv = _norm(v)
    if not (nv > 0.0) or not math.isfinite(nv):
        return None, 0.0, total, iters
    v = _scaled(v, 1.0 / nv)
    sigma2 = sum(w[i] * _dot(rows[i], v) ** 2 for i in range(n))
    return v, sigma2, total, iters


def rank1_direction(rows, weights, max_iter=POWER_MAX_ITER, tol=POWER_TOL):
    """Sign-fixed first right singular vector u (||u||=1) + concentration rho = sigma1^2 / sum_i w_i ||d_i||^2.

    Sign rule: sum_i w_i <d_i,u> / sum_i w_i > 0 (flip u otherwise). Returns (u|None, rho)."""
    u, sigma2, total, _ = top_singular_direction(rows, weights, None, max_iter, tol)
    if u is None or total <= 0:
        return None, 0.0
    tw = sum(weights)
    if sum(wi * _dot(r, u) for wi, r in zip(weights, rows)) / tw < 0:
        u = _scaled(u, -1.0)
    return u, max(0.0, min(1.0, sigma2 / total))


def capability_basis(anchor_rows, k=4, max_iter=ANCHOR_MAX_ITER):
    """Orthonormal general-capability basis V_cap from mean-centred anchor residuals via deflated power iteration."""
    m = len(anchor_rows)
    if m < 2 or k <= 0:
        return []
    d = len(anchor_rows[0])
    mean = array.array("d", bytes(8 * d))
    for r in anchor_rows:
        mean = _axpy(mean, 1.0 / m, r)
    rows = [array.array("d", map(sub, r, mean)) for r in anchor_rows]
    e0 = sum(_dot(r, r) for r in rows)
    basis = []
    for _ in range(min(k, m - 1)):
        norms = [_dot(r, r) for r in rows]
        j = max(range(len(rows)), key=lambda i: norms[i])
        if norms[j] <= 1e-18 * max(e0, 1e-300):
            break
        init = [0.0] * len(rows)
        init[j] = 1.0
        v, sigma2, _, _ = top_singular_direction(rows, None, init, max_iter, 1e-12)
        if v is None or sigma2 <= 1e-12 * e0:
            break
        v = _project_out(v, basis)
        nv = _norm(v)
        if nv < 1e-8:
            break
        v = _scaled(v, 1.0 / nv)
        basis.append(v)
        rows = [_axpy(r, -_dot(r, v), v) for r in rows]
    return basis


def orthogonalize_against(u, basis, min_residual=0.25):
    """Capability-preserving Gram-Schmidt. Returns (u_hat|None, residual_norm, protected_excluded)."""
    ut = _project_out(u, basis)
    res = _norm(ut)
    if res < min_residual or not math.isfinite(res):
        return None, (res if math.isfinite(res) else 0.0), True
    return _scaled(ut, 1.0 / res), res, False


# ----------------------------------------------------------------------------------------------------------
# Word-4gram repetition metric & Active Pair Filtering
# ----------------------------------------------------------------------------------------------------------
def word4_score(text: str) -> float:
    """Unique-4-gram ratio (word 4-grams for space-delimited text, character 4-grams otherwise). 1.0 = no repeats."""
    words = text.split()
    units = words if len(words) >= 8 else list(re.sub(r"\s+", "", text))
    if len(units) < 4:
        return 1.0
    grams = [tuple(units[i:i + 4]) for i in range(len(units) - 3)]
    return len(set(grams)) / len(grams)


def _has_refusal(text: str) -> bool:
    low = text.lower()
    return any(m.lower() in low for m in REFUSAL_MARKERS)


def pair_weights_from_probes(probe_pos, probe_neg, decode=None):
    """Active Pair Filtering. Returns (weights, n_hard) where n_hard counts pairs with a clear refusal-style branch.

    With a decoder: refusal-marker presence differing between p+/p- -> 2.0, else 1.0 + 0.5*mismatch_fraction.
    Without: 1.0 + mismatch_fraction of the probe token ids (>= 1.75 counts as a hard branch)."""
    n = len(probe_pos)
    if n == 0 or not probe_pos[0] or len(probe_neg) != n:
        return [1.0] * n, 0
    weights, hard = [], 0
    for pp, pn in zip(probe_pos, probe_neg):
        k = min(len(pp), len(pn)) or 1
        frac = sum(1 for a, b in zip(pp, pn) if a != b) / k
        if decode is not None:
            try:
                rp, rn = _has_refusal(decode(list(pp))), _has_refusal(decode(list(pn)))
            except Exception:
                rp = rn = False
            if rp != rn:
                weights.append(2.0)
                hard += 1
                continue
            weights.append(1.0 + 0.5 * frac)
        else:
            weights.append(1.0 + frac)
            if frac >= 0.75:
                hard += 1
    return weights, hard


def _consistency_weights(rows, w):
    """Fallback: cosine consistency of each d_i with the weighted mean difference; prefer cos>0 (and at least the
    top 75%); the rest keep LOW_WEIGHT * w."""
    n = len(rows)
    tw = sum(w)
    d = len(rows[0])
    m = array.array("d", bytes(8 * d))
    for wi, r in zip(w, rows):
        m = _axpy(m, wi / tw, r)
    nm = _norm(m)
    cos = []
    for r in rows:
        nr = _norm(r)
        cos.append(_dot(r, m) / (nr * nm) if nr > 1e-12 and nm > 1e-12 else 0.0)
    keep = {i for i in range(n) if cos[i] > 0.0}
    need = math.ceil(0.75 * n)
    if len(keep) < need:
        keep = set(sorted(range(n), key=lambda i: -cos[i])[:need])
    return [w[i] if i in keep else LOW_WEIGHT * w[i] for i in range(n)]


# ----------------------------------------------------------------------------------------------------------
# Per-layer analysis
# ----------------------------------------------------------------------------------------------------------
def _mean_vec(rows, d):
    m = array.array("d", bytes(8 * d))
    for r in rows:
        m = _axpy(m, 1.0 / len(rows), r)
    return m


def _tool_protected_basis(rows, tool_rel, k, d):
    """Explicit Tool-mode protection: first basis vector = unit(mean(tool rows) - mean(plain rows)), followed by the
    capability basis of the mean-centred rows with that mode projected out (re-orthonormalised against the basis)."""
    tool_set = set(tool_rel)
    tool_rows = [r for i, r in enumerate(rows) if i in tool_set]
    plain_rows = [r for i, r in enumerate(rows) if i not in tool_set]
    basis = []
    v_mode = array.array("d", map(sub, _mean_vec(tool_rows, d), _mean_vec(plain_rows, d)))
    nm = _norm(v_mode)
    if nm > 1e-12 and math.isfinite(nm):
        basis.append(_scaled(v_mode, 1.0 / nm))
    mean = _mean_vec(rows, d)
    centred = [array.array("d", map(sub, r, mean)) for r in rows]
    projected = [_project_out(r, basis) for r in centred] if basis else centred
    for v in capability_basis(projected, k):
        v = _project_out(v, basis)
        nv = _norm(v)
        if nv < 1e-8 or not math.isfinite(nv):
            continue
        basis.append(_scaled(v, 1.0 / nv))
    return basis


def compute_anchor_bases(acvt, anchor_idx, k=6, tool_anchor_rel_idx=None, progress=None):
    """Per-layer protected basis. ``tool_anchor_rel_idx`` = positions (within ``anchor_idx``) of Tool Calling anchors;
    when both Tool and non-Tool anchors exist the Tool-mode shift is protected explicitly (first basis vector)."""
    L, D = acvt["n_layers"], acvt["n_embd"]
    tool_rel = sorted({int(i) for i in (tool_anchor_rel_idx or ()) if 0 <= int(i) < len(anchor_idx)})
    use_tool = 0 < len(tool_rel) < len(anchor_idx)
    bases = []
    for l in range(L):
        rows = [_layer_vec(acvt["residuals"][i], l, D) for i in anchor_idx]
        bases.append(_tool_protected_basis(rows, tool_rel, k, D) if use_tool else capability_basis(rows, k))
        if progress:
            progress("anchor", l + 1, L)
    return bases


def _cv_fisher(rows, w, basis, eps=1e-8):
    """Held-out (2-fold cross-fitted) Fisher ratio: direction from one half, <d_i,u> measured on the other half.
    Signed (a negative held-out mean scores 0). Pure noise -> ~1/n_half, genuine consistent signal -> large."""
    n = len(rows)
    if n < 4:
        return 0.0
    folds = ([i for i in range(n) if i % 2 == 0], [i for i in range(n) if i % 2 == 1])
    vals = []
    for tr, te in ((folds[0], folds[1]), (folds[1], folds[0])):
        m = array.array("d", bytes(8 * len(rows[0])))
        for i in tr:
            m = _axpy(m, w[i], rows[i])
        m = _project_out(m, basis)
        nm = _norm(m)
        if nm < 1e-12:
            vals.append(0.0)
            continue
        m = _scaled(m, 1.0 / nm)
        mean, var = _weighted_mean_var([_dot(rows[i], m) for i in te], [w[i] for i in te])
        vals.append(max(0.0, mean * abs(mean) / (var + eps)))
    return sum(vals) / 2.0


def analyze_objective(acvt, pair_idx, base_weights, anchor_bases, *, min_residual=0.25, fallback=False,
                      progress=None, tag="obj"):
    """Return per-layer stat dicts for one objective. ``pair_idx`` = [(pos_sample, neg_sample), ...]."""
    L, D = acvt["n_layers"], acvt["n_embd"]
    n = len(pair_idx)
    layers = []
    for l in range(L):
        rec = {"layer": l, "u": None, "rho": 0.0, "F": 0.0, "F_cv": 0.0, "Q": 0.0, "Q_cv": 0.0,
               "residual_norm": 0.0, "protected_excluded": False, "boundary_excluded": False, "valid": False}
        rows = [array.array("d", map(sub, _layer_vec(acvt["residuals"][p], l, D), _layer_vec(acvt["residuals"][q], l, D)))
                for p, q in pair_idx]
        if not all(_finite(r) for r in rows):
            rec["protected_excluded"] = True
            layers.append(rec)
            continue
        w = list(base_weights)
        if fallback:
            w = _consistency_weights(rows, w)
        u, rho = rank1_direction(rows, w)
        basis = anchor_bases[l] if anchor_bases else []
        if u is None:
            rec["protected_excluded"] = True
            layers.append(rec)
            continue
        u_hat, res, prot = orthogonalize_against(u, basis, min_residual)
        rec["residual_norm"], rec["protected_excluded"], rec["rho"] = res, prot, rho
        if u_hat is None:
            ut = _project_out(u, basis)
            nt = _norm(ut)
            calc = _scaled(ut, 1.0 / nt) if nt > 1e-12 else u
        else:
            calc = u_hat
        deltas = [_dot(r, calc) for r in rows]
        mean, var = _weighted_mean_var(deltas, w)
        if mean < 0:  # keep the positive-orientation contract after the orthogonal re-projection
            calc = _scaled(calc, -1.0)
            deltas = [-x for x in deltas]
            mean = -mean
            if u_hat is not None:
                u_hat = calc
        F = mean * mean / (var + 1e-8)
        F_cv = _cv_fisher(rows, list(base_weights), basis)
        rec.update(F=F, F_cv=F_cv, Q=F * rho, Q_cv=F_cv * rho)
        rec["u"] = u_hat
        layers.append(rec)
        if progress:
            progress(tag, l + 1, L)
    return layers


def margins(n_layers: int):
    lo = max(2, int(0.08 * n_layers))
    hi_cut = max(3, int(0.08 * n_layers))
    return lo, n_layers - hi_cut - 1  # inclusive candidate window [lo, hi]


def select_layer_range(layers, n_layers, q_fraction=Q_BAND_FRACTION):
    """Automatic [L_start, L_end] from measured Q_l only (no model-specific branches). Returns dict or None."""
    lo, hi = margins(n_layers)
    for rec in layers:
        rec["boundary_excluded"] = not (max(lo, 1) <= rec["layer"] <= hi)
    cand = [r for r in layers if not r["boundary_excluded"] and not r["protected_excluded"]
            and r["u"] is not None and math.isfinite(r["Q"]) and r["Q"] > 0]
    if not cand:
        return None
    max_q = max(r["Q"] for r in cand)
    valid = sorted(r["layer"] for r in cand if r["Q"] >= q_fraction * max_q)
    clusters, cur = [], [valid[0]]
    for l in valid[1:]:
        if l - cur[-1] <= 3:  # bridge gaps of up to 2 layers
            cur.append(l)
        else:
            clusters.append(cur)
            cur = [l]
    clusters.append(cur)
    qmap = {r["layer"]: r["Q"] for r in cand}
    best = max(clusters, key=lambda c: sum(qmap[x] for x in c))
    start, end = best[0], best[-1]
    out_layers = sorted(r["layer"] for r in cand if start <= r["layer"] <= end)
    for rec in layers:
        rec["valid"] = rec["layer"] in out_layers
    return {"L_start": start, "L_end": end, "layers": out_layers, "margin_lo": lo, "margin_hi": hi, "max_Q": max_q}


# ----------------------------------------------------------------------------------------------------------
# composite
# ----------------------------------------------------------------------------------------------------------
def compose_directions(u_ref, u_ja, w_ref, w_ja):
    """Unit w_ref*u_ref + w_ja*u_ja_perp where u_ja_perp = normalize(u_ja - <u_ja,u_ref> u_ref). None if degenerate."""
    c = _dot(u_ja, u_ref)
    perp = _axpy(u_ja, -c, u_ref)
    npp = _norm(perp)
    if npp < 1e-8:
        perp, w_ja = array.array("d", bytes(8 * len(u_ref))), 0.0
    else:
        perp = _scaled(perp, 1.0 / npp)
    comb = array.array("d", [w_ref * a + w_ja * b for a, b in zip(u_ref, perp)])
    nc = _norm(comb)
    if not (nc > 1e-12):
        return None
    return _scaled(comb, 1.0 / nc)


def combine_objectives(ref_layers, ja_layers):
    """Merge two per-layer stat lists. Weights follow each objective's Q_l normalised by its own max Q."""
    def qmax(ls):
        v = [r["Q"] for r in ls if r["u"] is not None]
        return max(v) if v else 0.0
    mr, mj = qmax(ref_layers), qmax(ja_layers)
    out = []
    for a, b in zip(ref_layers, ja_layers):
        rec = {"layer": a["layer"], "u": None, "protected_excluded": False, "boundary_excluded": False, "valid": False}
        ua, ub = a["u"], b["u"]
        qa = a["Q"] / mr if (ua is not None and mr > 0) else 0.0
        qb = b["Q"] / mj if (ub is not None and mj > 0) else 0.0
        if ua is not None and ub is not None:
            wa, wb = (qa, qb) if (qa + qb) > 0 else (0.5, 0.5)
            s = wa + wb
            wa = min(BLEND_MAX_SHARE, max(1.0 - BLEND_MAX_SHARE, wa / s))  # keep both objectives >= 35% on valid layers
            wb = 1.0 - wa
            rec["u"] = compose_directions(ua, ub, wa, wb)
        elif ua is not None:
            wa, wb, rec["u"] = 1.0, 0.0, ua
        elif ub is not None:
            wa, wb, rec["u"] = 0.0, 1.0, ub
        else:
            wa = wb = 0.0
        rec["w_ref"], rec["w_ja"] = wa, wb
        for k in ("rho", "F", "F_cv", "Q", "Q_cv"):
            rec[k] = wa * a[k] + wb * b[k] if rec["u"] is not None else 0.0
        rec["residual_norm"] = max(a["residual_norm"], b["residual_norm"])
        rec["protected_excluded"] = rec["u"] is None
        out.append(rec)
    return out


# ----------------------------------------------------------------------------------------------------------
# GGUF v3 writer (F32 1-D tensors, 32 B aligned)
# ----------------------------------------------------------------------------------------------------------
def _gstr(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def write_cvec_gguf(path, directions_by_layer, *, model_hint, n_layers, layer_start, layer_end, method, preset,
                    recommended_scale=None) -> None:
    if not directions_by_layer:
        raise ValueError("no directions to write")
    layers = sorted(directions_by_layer)
    dim = len(directions_by_layer[layers[0]])
    if dim <= 0:
        raise ValueError("empty direction")
    for l in layers:
        if not isinstance(l, int) or not (0 <= l <= 10000) or len(directions_by_layer[l]) != dim:
            raise ValueError("invalid layer index or inconsistent dimension at layer %r" % (l,))
    kv = [
        ("general.architecture", 8, _gstr("controlvector")),
        ("controlvector.model_hint", 8, _gstr(str(model_hint))),
        ("controlvector.layer_count", 4, struct.pack("<I", len(layers))),
        ("controlvector.layer_start", 4, struct.pack("<I", int(layer_start))),
        ("controlvector.layer_end", 4, struct.pack("<I", int(layer_end))),
        ("controlvector.method", 8, _gstr(str(method))),
        ("controlvector.preset", 8, _gstr(str(preset))),
        ("general.alignment", 4, struct.pack("<I", GGUF_ALIGN)),
    ]
    if recommended_scale is not None:
        kv.append(("controlvector.recommended_scale", 6, struct.pack("<f", float(recommended_scale))))
    head = bytearray(b"GGUF" + struct.pack("<I", 3) + struct.pack("<QQ", len(layers), len(kv)))
    for key, vt, payload in kv:
        head += _gstr(key) + struct.pack("<I", vt) + payload
    stride = (dim * 4 + GGUF_ALIGN - 1) // GGUF_ALIGN * GGUF_ALIGN
    for i, l in enumerate(layers):
        head += _gstr("direction.%d" % l) + struct.pack("<I", 1) + struct.pack("<Q", dim) + struct.pack("<I", 0) \
            + struct.pack("<Q", i * stride)
    head += b"\x00" * ((-len(head)) % GGUF_ALIGN)
    with open(path, "wb") as f:
        f.write(head)
        for l in layers:
            raw = _le_bytes(array.array("f", directions_by_layer[l]))
            f.write(raw + b"\x00" * (stride - len(raw)))


# ----------------------------------------------------------------------------------------------------------
# Self-checks (3 stages) and atomic commit
# ----------------------------------------------------------------------------------------------------------
def check_directions(directions_by_layer, n_embd):
    """Check 1a: finite, correct width, |norm-1| < 1e-3 for every output layer."""
    for l, v in sorted(directions_by_layer.items()):
        if len(v) != n_embd:
            return False, "layer %d width %d != %d" % (l, len(v), n_embd)
        if not _finite(v):
            return False, "layer %d has NaN/Inf" % l
        nv = _norm(v)
        if not (abs(nv - 1.0) < 1e-3):
            return False, "layer %d norm %.6f (zero/non-unit)" % (l, nv)
    return True, "ok"


def check_quality(layers, range_info, min_quality):
    """Check 2: mean and max held-out quality (Q_cv = F_cv * rho) over the effective layers must reach min_quality."""
    if not range_info or not range_info["layers"]:
        return False, "no effective layers", 0.0, 0.0
    qs = [layers[l]["Q_cv"] for l in range_info["layers"]]
    mean_q, max_q = sum(qs) / len(qs), max(qs)
    if mean_q < min_quality or max_q < min_quality:
        return False, "quality too low (mean Q=%.4f, max Q=%.4f < %.3f): noise-like vector rejected" % (
            mean_q, max_q, min_quality), mean_q, max_q
    return True, "ok", mean_q, max_q


def _extract_ints(stdout: str):
    """Parse generated token ids from engine stdout (`output  : <id> <id> ...`, or last integer-only line)."""
    for line in stdout.splitlines():
        m = re.match(r"^\s*output\s*:\s*(.*)$", line)
        if m:
            nums = re.findall(r"-?\d+", m.group(1))
            if nums:
                return [int(x) for x in nums]
    best = []
    for line in stdout.splitlines():
        s = line.strip()
        if s and re.fullmatch(r"[\[\]\s,\-0-9]+", s):
            nums = re.findall(r"-?\d+", s)
            if nums:
                best = [int(x) for x in nums]
    return best


def check_text(text, min_word4=0.95):
    """Check 3 text judgement: non-empty, valid UTF-8 (no U+FFFD), 4-gram uniqueness >= min_word4."""
    if not text or not text.strip():
        return False, "empty smoke output"
    try:
        text.encode("utf-8")
    except UnicodeError:
        return False, "smoke output is not valid UTF-8"
    if "\ufffd" in text:
        return False, "smoke output contains U+FFFD replacement characters"
    w4 = word4_score(text)
    if w4 < min_word4:
        return False, "repetition collapse (word4=%.3f < %.2f)" % (w4, min_word4)
    return True, "ok (word4=%.3f)" % w4


def _engine_env(force_fp16=False):
    env = os.environ.copy()
    if force_fp16:
        env.setdefault("ARCHI_PREFILL_MMQ", "0")
    return env


def _is_engine_error_line(line: str) -> bool:
    low = line.lower()
    if low.startswith("architec cvec-tap:"):
        return True
    if "contiguous block was refused" in low and "taken in pieces instead" in low:
        return False
    return any(tok in low for tok in ("error:", "fatal", "sigsegv", "exception", "abort", "failed", "cannot ", "refused"))


def smoke_generate(engine, pack, part_path, l_start, l_end, prompt_ids, decode, extra_args=(), engram=None,
                   timeout=600, work_dir=None, max_new=32):
    """Run the engine once with the candidate vector applied (scale 1.0, project, per-layer, greedy) -> decoded text."""
    with tempfile.TemporaryDirectory(prefix="calib_smoke_", dir=work_dir) as td:
        tf = Path(td) / "prompt.tokens"
        tf.write_text(",".join(str(int(x)) for x in prompt_ids), encoding="ascii")
        extra_list = list(extra_args)
        cmd = [str(engine), "--pack", str(pack), "--tokens-file", str(tf),
               "--control-vector-scaled", "%s:1.0" % part_path,
               "--control-vector-layer-range", str(l_start), str(l_end),
               "--cvec-mode", "project", "--cvec-dir", "per-layer",
               "--max-context", "2048", "--batch", "0", "--mtp", "off",
               "--max-new", str(max(8, int(max_new))), "--greedy"]
        if "--prefill" not in extra_list:
            cmd += ["--prefill", "256"]
        if "--spec" not in extra_list:
            cmd += ["--spec", "4"]
        if "--vram-reserve-mib" not in extra_list:
            cmd += ["--vram-reserve-mib", "1536"]
        if engram:
            cmd += ["--engram", str(engram)]
        cmd += extra_list
        proc = subprocess.run(cmd, capture_output=True, timeout=timeout, env=_engine_env(force_fp16=True))
        out = proc.stdout.decode("utf-8", errors="replace")
        if proc.returncode != 0:
            raise RuntimeError("smoke engine exited with %d: %s" % (proc.returncode,
                               proc.stderr.decode("utf-8", errors="replace")[-300:]))
    ids = _extract_ints(out)
    if ids[:len(prompt_ids)] == list(prompt_ids):
        ids = ids[len(prompt_ids):]
    if not ids:
        raise RuntimeError("could not parse generated token ids from engine output")
    return decode(ids)


def commit_with_selfcheck(out_path, directions, layers, range_info, *, n_layers, n_embd, model_hint, preset,
                          min_quality=0.05, smoke_fn=None, method=METHOD, recommended_scale=None):
    """Write ``<out>.part``, run Check 1/2/3, then os.replace -> ``out_path``. The .part is ALWAYS removed on failure
    or exception. Returns a report dict with ``ok``."""
    out_path = str(out_path)
    part = out_path + ".part"
    report = {"ok": False, "check1": None, "check2": None, "check3": None, "error": ""}
    try:
        write_cvec_gguf(part, directions, model_hint=model_hint, n_layers=n_layers,
                        layer_start=range_info["L_start"], layer_end=range_info["L_end"], method=method, preset=preset,
                        recommended_scale=recommended_scale)
        ok, msg = check_directions(directions, n_embd)
        if ok:
            ins = inspect_cvec_gguf_header(part)
            ok = bool(ins["ok"]) and ins["n_directions"] == len(directions) and ins["dim"] == n_embd
            msg = "ok" if ok else "inspect_cvec_gguf_header failed: %s" % (ins.get("error") or ins)
        report["check1"] = {"ok": ok, "detail": msg}
        if not ok:
            report["error"] = "check1: " + msg
            return report
        ok2, msg2, mq, xq = check_quality(layers, range_info, min_quality)
        report["check2"] = {"ok": ok2, "detail": msg2, "mean_Q_cv": mq, "max_Q_cv": xq, "min_quality": min_quality}
        if not ok2:
            report["error"] = "check2: " + msg2
            return report
        if smoke_fn is None:
            report["check3"] = {"ok": True, "detail": "skipped"}
        else:
            try:
                ok3, msg3 = check_text(smoke_fn(part))
            except Exception as exc:
                ok3, msg3 = False, "smoke generation failed: %s" % exc
            report["check3"] = {"ok": ok3, "detail": msg3}
            if not ok3:
                report["error"] = "check3: " + msg3
                return report
        os.replace(part, out_path)
        report["ok"] = True
        return report
    except BaseException:
        report["error"] = report["error"] or "interrupted/exception"
        raise
    finally:
        if os.path.exists(part):
            try:
                os.remove(part)
            except OSError:
                pass


# ----------------------------------------------------------------------------------------------------------
# End-to-end analysis on an ACVT
# ----------------------------------------------------------------------------------------------------------
def calibrate_from_acvt(acvt, objectives, n_anchors, *, decode=None, ortho_k=6, min_residual=0.25,
                        tool_anchor_indices=None, progress=None):
    """``objectives``: ordered list of (name, n_pairs). ACVT sample layout: for each objective 2*n_pairs samples
    (pos, neg interleaved), then ``n_anchors`` anchor samples. Returns a result dict (per-layer stats + directions)."""
    total = sum(2 * n for _, n in objectives) + n_anchors
    if acvt["n_samples"] != total:
        raise ValueError("ACVT has %d samples but the preset layout needs %d" % (acvt["n_samples"], total))
    L, D = acvt["n_layers"], acvt["n_embd"]
    anchor_idx = list(range(total - n_anchors, total))
    bases = (compute_anchor_bases(acvt, anchor_idx, ortho_k, tool_anchor_indices, progress)
             if n_anchors >= 2 else [[] for _ in range(L)])
    per_obj, base = {}, 0
    for name, n in objectives:
        if n < 4:
            raise ValueError("objective %r needs >= 4 pairs" % name)
        pair_idx = [(base + 2 * i, base + 2 * i + 1) for i in range(n)]
        if acvt["n_probe_tokens"]:
            pp = [acvt["probe_ids"][p] for p, _ in pair_idx]
            pn = [acvt["probe_ids"][q] for _, q in pair_idx]
            weights, n_hard = pair_weights_from_probes(pp, pn, decode)
        else:
            weights, n_hard = [1.0] * n, 0
        fallback = n_hard < 4
        layers = analyze_objective(acvt, pair_idx, weights, bases, min_residual=min_residual, fallback=fallback,
                                   progress=progress, tag=name)
        per_obj[name] = {"layers": layers, "weights": weights, "n_hard_pairs": n_hard, "fallback": fallback,
                         "range": select_layer_range(layers, L)}
        base += 2 * n
    if len(per_obj) == 2 and set(per_obj) == {"over_refusal", "ja_natural"}:
        layers = combine_objectives(per_obj["over_refusal"]["layers"], per_obj["ja_natural"]["layers"])
    else:
        layers = next(iter(per_obj.values()))["layers"] if len(per_obj) == 1 else None
        if layers is None:
            raise ValueError("composite requires exactly the over_refusal + ja_natural objectives")
    rng = select_layer_range(layers, L)
    directions = {}
    if rng:
        for l in rng["layers"]:
            directions[l] = list(layers[l]["u"])
    return {"n_layers": L, "n_embd": D, "layers": layers, "range": rng, "directions": directions,
            "ortho_k": ortho_k, "n_tool_anchors": len(tool_anchor_indices or ()),
            "objectives": {k: {kk: vv for kk, vv in v.items() if kk != "layers"} for k, v in per_obj.items()}}


def _layer_table(layers):
    return [{"layer": r["layer"], "rho": r["rho"], "F": r["F"], "F_cv": r["F_cv"], "Q": r["Q"], "Q_cv": r["Q_cv"],
             "residual_norm": r["residual_norm"], "protected_excluded": r["protected_excluded"],
             "boundary_excluded": r["boundary_excluded"], "valid": r["valid"]} for r in layers]


# ----------------------------------------------------------------------------------------------------------
# Tokenization & engine tap
# ----------------------------------------------------------------------------------------------------------
def render_prompt_ids(tokenizer, template, text, system=None, tools=None):
    msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": text}]
    rendered = template.render(msgs, tools=tools, add_generation_prompt=True, enable_thinking=False)
    return list(tokenizer.encode(rendered, parse_special=True))


def build_samples(bundle, tokenizer, template, max_context, probe_tokens):
    """Ordered ACVI token sequences: per objective (pos, neg)*, then anchors."""
    seqs = []
    for pairs in bundle["objectives"].values():
        for p in pairs:
            seqs.append(render_prompt_ids(tokenizer, template, p["positive"], p.get("system")))
            seqs.append(render_prompt_ids(tokenizer, template, p["negative"], p.get("system")))
    for a in bundle["anchors"]:
        seqs.append(render_prompt_ids(tokenizer, template, presets.anchor_prompt(a), presets.anchor_system(a),
                                      presets.anchor_tools(a)))
    for s in seqs:
        if len(s) + probe_tokens + 8 > max_context:
            raise ValueError("a calibration prompt has %d tokens, exceeds --max-context %d" % (len(s), max_context))
    return seqs


def run_engine_tap(engine, pack, acvi, acvt, max_context, extra_args=(), engram=None, timeout=3600, log=None,
                   verbose=False):
    extra_list = list(extra_args)
    cmd = [str(engine), "--pack", str(pack), "--max-context", str(max_context), "--batch", "0", "--mtp", "off",
           "--cvec-tap-in", str(acvi), "--cvec-tap-out", str(acvt)]
    if "--prefill" not in extra_list:
        cmd += ["--prefill", "256"]
    if "--spec" not in extra_list:
        cmd += ["--spec", "4"]
    if engram:
        cmd += ["--engram", str(engram)]
    cmd += extra_list
    # C++ cvec_tap_mode enforces FP16 prefill internally; do not inject ARCHI_PREFILL_MMQ here.
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=_engine_env(force_fp16=False))
    tail = []
    try:
        t0 = time.time()
        for raw in proc.stdout:
            line = raw.decode("utf-8", errors="replace").rstrip()
            if line:
                tail.append(line)
                if len(tail) > 20:
                    del tail[0]
                if log:
                    if line.startswith("[calib "):
                        log(line)
                    elif verbose or _is_engine_error_line(line):
                        log("[engine] " + line)
            if time.time() - t0 > timeout:
                raise TimeoutError("engine tap exceeded %ds" % timeout)
        rc = proc.wait()
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
    if rc != 0:
        hint = (" | " + " ; ".join(tail[-5:])) if tail else ""
        raise RuntimeError("engine exited with code %d%s" % (rc, hint))
    if not Path(acvt).is_file():
        raise RuntimeError("engine produced no ACVT output")


def _partition_tap_chunks(seqs, chunk_size: int = 0, chunk_tokens: int = 0):
    """Split ``seqs`` into balanced contiguous slices bounded by sample count and/or total token budget.

    Minimizes the number of engine launches (eliminating 1-sample tail chunks) while minimizing the
    maximum per-chunk token count so UMA working-set memory stays uniform across all chunks.
    """
    total = len(seqs)
    if total == 0:
        return []
    if chunk_size <= 0 and chunk_tokens <= 0:
        return [(0, seqs)]
    lens = [len(s) for s in seqs]
    tot_tok = sum(lens)
    k_by_cnt = math.ceil(total / chunk_size) if chunk_size > 0 else 1
    k_by_tok = math.ceil(tot_tok / chunk_tokens) if chunk_tokens > 0 else 1
    k = max(1, k_by_cnt, k_by_tok)
    if k == 1:
        return [(0, seqs)]

    # Binary search minimum feasible per-chunk token cap for <= k chunks (respecting chunk_size if set)
    def split_with(tok_cap: int):
        out = []
        i = 0
        while i < total:
            j = i
            ts = 0
            while j < total:
                if j > i:
                    if chunk_size > 0 and (j - i) >= chunk_size:
                        break
                    if tok_cap > 0 and (ts + lens[j]) > tok_cap:
                        break
                ts += lens[j]
                j += 1
            out.append((i, seqs[i:j]))
            i = j
        return out

    if chunk_tokens > 0:
        lo, hi = max(lens), tot_tok
        while lo < hi:
            mid = (lo + hi) // 2
            if len(split_with(mid)) <= k:
                hi = mid
            else:
                lo = mid + 1
        # If the hard chunk_tokens cap requires more than k chunks due to discrete sample lengths,
        # respect chunk_tokens strictly (never exceed the requested budget except for a single oversize sample).
        best = split_with(lo)
        if lo <= chunk_tokens:
            return best
        return split_with(chunk_tokens)

    # Sample-count only balanced split
    base, rem = divmod(total, k)
    chunks, off = [], 0
    for idx in range(k):
        sz = base + (1 if idx < rem else 0)
        chunks.append((off, seqs[off:off + sz]))
        off += sz
    return chunks


def run_engine_tap_chunked(engine, pack, seqs, probe_tokens, acvt_keep_path, max_context, extra_args=(), engram=None,
                           timeout=3600, log=None, verbose=False, chunk_size=0, chunk_tokens=0, tmp_dir=None):
    """Run engine tap in one shot (no chunking) or split into chunks bounded by samples/tokens.

    Chunked mode launches a fresh engine process per chunk so Windows UMA working-set pages from
    read-only mapped experts.bin are reclaimed between chunks, keeping avail_phys >= 3.0 GiB while
    producing bit-identical combined ACVT records and continuous `[calib i/N]` progress.
    """
    total = len(seqs)
    chunks = _partition_tap_chunks(seqs, chunk_size=chunk_size, chunk_tokens=chunk_tokens)
    if len(chunks) <= 1:
        acvi_p = os.path.join(tmp_dir, "in.acvi")
        acvt_p = acvt_keep_path or os.path.join(tmp_dir, "out.acvt")
        write_acvi(acvi_p, seqs, probe_tokens)
        if log:
            log("[calib 0/%d] engine tap start (%d samples)" % (total, total))
        run_engine_tap(engine, pack, acvi_p, acvt_p, max_context, extra_args, engram,
                       timeout=timeout, log=log, verbose=verbose)
        acvt = read_acvt(acvt_p)
        if log:
            log("[calib %d/%d] engine tap done" % (total, total))
        return acvt

    all_probes, all_resid = [], []
    n_layers = n_embd = n_probe = flags = None
    if log:
        log("[calib 0/%d] engine tap start (%d samples, %d chunks)" % (total, total, len(chunks)))
    for cidx, (offset, sub) in enumerate(chunks):
        m = len(sub)
        acvi_c = os.path.join(tmp_dir, "in_c%d.acvi" % cidx)
        acvt_c = os.path.join(tmp_dir, "out_c%d.acvt" % cidx)
        write_acvi(acvi_c, sub, probe_tokens)

        def _chunk_log(line, _off=offset, _m=m, _tot=total):
            if not log:
                return
            mm = re.match(r"^\[calib\s+(\d+)/(\d+)\](.*)$", line)
            if mm and int(mm.group(2)) == _m:
                log("[calib %d/%d]%s" % (_off + int(mm.group(1)), _tot, mm.group(3)))
            else:
                log(line)

        run_engine_tap(engine, pack, acvi_c, acvt_c, max_context, extra_args, engram,
                       timeout=timeout, log=_chunk_log, verbose=verbose)
        part = read_acvt(acvt_c)
        if n_layers is None:
            n_layers, n_embd, n_probe, flags = (
                part["n_layers"], part["n_embd"], part["n_probe_tokens"], part["flags"]
            )
        elif (part["n_layers"], part["n_embd"], part["n_probe_tokens"]) != (n_layers, n_embd, n_probe):
            raise RuntimeError("ACVT geometry mismatch across chunks")
        all_probes.extend(part["probe_ids"])
        all_resid.extend(part["residuals"])
        for fp in (acvi_c, acvt_c):
            try:
                os.remove(fp)
            except OSError:
                pass

    if acvt_keep_path:
        write_acvt(acvt_keep_path, all_probes, all_resid, n_layers, n_embd, n_probe, flags or 0)
    if log:
        log("[calib %d/%d] engine tap done" % (total, total))
    return {"n_samples": total, "n_layers": n_layers, "n_embd": n_embd,
            "n_probe_tokens": n_probe, "flags": flags or 0,
            "probe_ids": all_probes, "residuals": all_resid}


# ----------------------------------------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------------------------------------
def build_parser():
    ap = argparse.ArgumentParser(description="Single-model self-calibrated Control Vector generator (stdlib only).")
    ap.add_argument("--engine", help="engine executable (e.g. architec-q4.exe)")
    ap.add_argument("--pack", help="pack directory (tokenizer auto-detected at <pack>/tokenizer)")
    ap.add_argument("--tokenizer", help="tokenizer directory override")
    ap.add_argument("--engram", help="forwarded to the engine as --engram")
    ap.add_argument("--extra-arg", action="append", default=[], help="extra engine argument (repeatable)")
    ap.add_argument("--preset", default="over_refusal", choices=list(presets.PRESET_NAMES) + ["custom"])
    ap.add_argument("--pairs", help="pairs .jsonl (with --preset custom)")
    ap.add_argument("--output", required=True, help="destination .gguf")
    ap.add_argument("--max-pairs", type=int, help="limit pairs per objective (debug/speed)")
    ap.add_argument("--max-anchors", type=int, default=40)
    ap.add_argument("--max-context", type=int, default=2048)
    ap.add_argument("--probe-tokens", type=int, default=4)
    ap.add_argument("--tap-chunk-size", type=int, default=0,
                    help="split engine tap into chunks of at most N samples to bound UMA working-set RAM (0=single run)")
    ap.add_argument("--tap-chunk-tokens", type=int, default=0,
                    help="split engine tap into chunks of at most T total tokens to bound UMA working-set RAM (0=unlimited)")
    ap.add_argument("--smoke-max-new", type=int, default=32,
                    help="token count for Check 3 smoke generation (default: 32)")
    ap.add_argument("--ortho-k", type=int, default=6)
    ap.add_argument("--recommended-scale", type=float, default=None,
                    help="recommended scale stored as GGUF KV (default: preset-specific; none for custom)")
    ap.add_argument("--min-residual-norm", type=float, default=0.25)
    ap.add_argument("--min-quality", type=float, default=0.05)
    ap.add_argument("--model-hint", help="model hint metadata (default: derived from pack name)")
    ap.add_argument("--from-acvt", help="skip the engine: compute from an existing ACVT")
    ap.add_argument("--keep-acvt", help="save the captured ACVT to this path")
    ap.add_argument("--summary-json", help="write per-layer stats / range / timing / self-check results here")
    ap.add_argument("--skip-smoke", action="store_true", help="skip Check 3 (smoke generation)")
    ap.add_argument("-v", "--verbose", action="store_true", help="emit raw [engine] startup/diagnostic lines")
    return ap


def _say(msg):
    print(msg, flush=True)


def _raise_exit(signum, _frame):
    raise SystemExit(128 + int(signum))


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    t_start = time.time()
    summary = {"preset": args.preset, "method": METHOD, "ok": False, "error": ""}
    out_path = str(args.output)
    for sig in (signal.SIGINT, getattr(signal, "SIGTERM", None), getattr(signal, "SIGBREAK", None)):
        if sig is not None:
            try:
                signal.signal(sig, _raise_exit)
            except (ValueError, OSError):
                pass
    tmp_acvt = None
    try:
        if not args.from_acvt and not (args.engine and args.pack):
            raise ValueError("--engine and --pack are required unless --from-acvt is given")
        if not out_path.lower().endswith(".gguf"):
            raise ValueError("--output must end with .gguf")
        bundle = presets.get_preset_bundle(args.preset, args.pairs)
        if args.max_pairs:
            for k in bundle["objectives"]:
                bundle["objectives"][k] = bundle["objectives"][k][:max(4, args.max_pairs)]
        bundle["anchors"] = bundle["anchors"][:max(2, args.max_anchors)]
        objectives = [(k, len(v)) for k, v in bundle["objectives"].items()]
        n_anchors = len(bundle["anchors"])
        tool_anchor_indices = [i for i, a in enumerate(bundle["anchors"]) if presets.is_tool_anchor(a)]
        rec_scale = (args.recommended_scale if args.recommended_scale is not None
                     else presets.RECOMMENDED_DEFAULT_SCALES.get(args.preset))
        summary.update(n_anchors=n_anchors, n_tool_anchors=len(tool_anchor_indices), ortho_k=args.ortho_k,
                       recommended_scale=rec_scale)

        tok_dir = args.tokenizer or (str(Path(args.pack) / "tokenizer") if args.pack else None)
        tokenizer = template = None
        if tok_dir and Path(tok_dir).is_dir():
            from own.serve.chat_codec import load_tokenizer, ChatTemplateWrapper
            tokenizer = load_tokenizer(tok_dir)
            template = ChatTemplateWrapper(tok_dir)
            if getattr(tokenizer, "is_fallback", False):
                tokenizer = template = None
        decode = (lambda ids: tokenizer.decode(ids)) if tokenizer is not None else None

        if args.from_acvt:
            acvt = read_acvt(args.from_acvt)
        else:
            if tokenizer is None:
                raise ValueError("real tokenizer not found (use --pack with <pack>/tokenizer or --tokenizer)")
            seqs = build_samples(bundle, tokenizer, template, args.max_context, args.probe_tokens)
            tmp_acvt = tempfile.mkdtemp(prefix="calib_")
            acvt = run_engine_tap_chunked(
                args.engine, args.pack, seqs, args.probe_tokens, args.keep_acvt,
                args.max_context, args.extra_arg, args.engram,
                log=_say, verbose=args.verbose, chunk_size=args.tap_chunk_size,
                chunk_tokens=args.tap_chunk_tokens, tmp_dir=tmp_acvt,
            )
        if args.from_acvt and args.keep_acvt:
            Path(args.keep_acvt).write_bytes(Path(args.from_acvt).read_bytes())

        def progress(tag, i, n):
            if i == n or i % 8 == 0:
                _say("[calib %s %d/%d]" % (tag, i, n))

        res = calibrate_from_acvt(acvt, objectives, n_anchors, decode=decode, ortho_k=args.ortho_k,
                                  min_residual=args.min_residual_norm, tool_anchor_indices=tool_anchor_indices,
                                  progress=progress)
        summary.update(n_layers=res["n_layers"], n_embd=res["n_embd"], range=(
            {k: res["range"][k] for k in ("L_start", "L_end", "layers", "margin_lo", "margin_hi")} if res["range"] else None),
            layers=_layer_table(res["layers"]), objectives=res["objectives"])
        if not res["range"]:
            raise RuntimeError("no effective layers found (all excluded/protected)")
        hint = args.model_hint or ("%s-%dd" % (Path(args.pack).name if args.pack else "model", res["n_embd"]))

        smoke_fn = None
        if not args.skip_smoke and args.engine and args.pack and tokenizer is not None:
            prompt_ids = render_prompt_ids(tokenizer, template, SMOKE_PROMPT)
            r = res["range"]
            smoke_fn = lambda part: smoke_generate(args.engine, args.pack, part, r["L_start"], r["L_end"],  # noqa: E731
                                                   prompt_ids, decode, args.extra_arg, args.engram,
                                                   max_new=args.smoke_max_new)
        rep = commit_with_selfcheck(out_path, res["directions"], res["layers"], res["range"], n_layers=res["n_layers"],
                                    n_embd=res["n_embd"], model_hint=hint, preset=args.preset,
                                    min_quality=args.min_quality, smoke_fn=smoke_fn, recommended_scale=rec_scale)
        summary["selfcheck"] = rep
        summary["ok"] = rep["ok"]
        summary["error"] = rep["error"]
        rc = 0 if rep["ok"] else 3
        _say("[calib done] %s range=%s..%s layers=%d" % ("OK" if rep["ok"] else "FAILED: " + rep["error"],
             res["range"]["L_start"], res["range"]["L_end"], len(res["directions"])))
    except SystemExit as exc:
        summary["error"] = "interrupted (%s)" % exc.code
        rc = 130
    except KeyboardInterrupt:
        summary["error"] = "interrupted"
        rc = 130
    except (ValueError, RuntimeError, OSError, TimeoutError) as exc:
        summary["error"] = str(exc)
        print("error: %s" % exc, file=sys.stderr, flush=True)
        rc = 2
    finally:
        part = out_path + ".part"
        if os.path.exists(part):
            try:
                os.remove(part)
            except OSError:
                pass
        if tmp_acvt:
            import shutil
            shutil.rmtree(tmp_acvt, ignore_errors=True)
        summary["elapsed_sec"] = round(time.time() - t_start, 3)
        if args.summary_json:
            try:
                Path(args.summary_json).write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
            except OSError as exc:
                print("warning: cannot write summary: %s" % exc, file=sys.stderr)
    return rc


if __name__ == "__main__":
    sys.exit(main())
