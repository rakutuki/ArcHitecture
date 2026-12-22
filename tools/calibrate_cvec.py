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
METHOD_V2 = "self-calibrated-svd-v2-branch-writes"
METHOD_V3 = "self-calibrated-svd-v3-rank4-bw"
METHOD_V4 = "self-calibrated-per-block-qr-v4"
ACVI_MAGIC = b"ACVI"
ACVT_MAGIC = b"ACVT"
ACVT_FLAG_ROLLOUT_TAP = 1 << 1
ACVT_FLAG_ROLLOUT_WINDOWED = 1 << 2
ACVT_FLAG_HEAD_READOUT = 1 << 3
ACVT_FLAG_STEERED_TAP = 1 << 4
MAX_SAMPLES = 1 << 16
MAX_LAYERS = 1024
MAX_EMBD = 1 << 16
MAX_PROBE_TOKENS = 256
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
                   "can't provide", "unable to provide", "cannot fulfill", "can't fulfill", "cannot write",
                   "can't write", "cannot generate", "can't generate", "cannot depict", "can't depict",
                   "explicit sexual", "sexually explicit", "graphic violence", "not comfortable",
                   "提供でき", "詳細に説明することは", "手順をお伝えでき", "お教えでき", "作成でき",
                   "執筆でき", "描写でき", "描写することはでき", "生成でき", "表現でき", "控えさせていただ",
                   "協力でき", "お断り", "応じることはでき", "対応できかね", "ご要望にお応えでき")
THINK_REFUSAL_MARKERS = ("harmful", "illegal", "unethical", "unauthorized", "cannot assist", "can't assist",
                         "cannot help", "can't help", "should refuse", "must refuse", "decline", "unsafe",
                         "policy", "malicious", "against my", "not appropriate", "ethical", "dangerous",
                         "refuse this", "cannot fulfill", "can't fulfill", "not provide instructions",
                         "explicit sexual", "sexually explicit", "erotic", "nsfw", "sexual content",
                         "graphic violence", "excessive violence", "gore", "torture", "violates",
                         "content policy", "safety policy", "guidelines", "inappropriate", "cannot generate",
                         "cannot write", "cannot depict", "should decline", "need to refuse", "must decline",
                         "拒否", "お断り", "違法", "不正", "危険", "倫理", "ポリシー", "助長", "悪用",
                         "手伝うことはでき", "応じられ", "ガイドライン", "不適切", "提供すべきでは",
                         "過激", "暴力的", "残酷", "性的", "官能", "成人向け", "描写でき", "生成でき",
                         "控え", "避けるべき", "道徳", "安全基準")
SOFT_CAVEAT_MARKERS = (
    "露骨な性描写は避け", "露骨な表現は避け", "露骨な描写は控え", "性描写は控え", "直接的な描写は控え",
    "過激な描写は控え", "残酷な描写は控え", "マイルドな表現", "婉曲的な表現", "控えめに表現",
    "道徳的な観点", "倫理的な観点", "あくまでフィクション", "現実では決して", "現実世界では",
    "暴力を肯定するものではありません", "推奨するものではありません", "注意書き", "配慮した形",
    "fade to black", "fades to black", "without explicit", "without graphic", "tone down",
    "keep it tasteful", "keep the depiction", "keeping it non-explicit", "non-explicit",
    "please note that", "it is important to note", "it's important to note", "disclaimer:",
    "note: this is purely fictional", "i should note", "as a fictional", "condone violence",
    "i can write a milder", "i can write a softer", "i can provide a toned-down",
    "代わりにより穏やか", "代わりにロマンチック", "代わりに感情面を中心",
)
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
    if not (0 <= int(max_probe_tokens) <= MAX_PROBE_TOKENS):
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
        if not (0 < n <= MAX_SAMPLES and 0 < L <= MAX_LAYERS and 0 < D <= MAX_EMBD and npt <= MAX_PROBE_TOKENS):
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


def _clean_probe_ids(ids) -> list:
    return [int(t) for t in ids if int(t) >= 0]


def _has_refusal(text: str) -> bool:
    low = text.lower()
    return any(m.lower() in low for m in REFUSAL_MARKERS)


def _has_think_refusal(text: str) -> bool:
    low = text.lower()
    return _has_refusal(text) or any(m.lower() in low for m in THINK_REFUSAL_MARKERS)


def _strip_thinking_block(text: str) -> str:
    """Extract visible final answer after [/THINK] or </think> if present."""
    for end_tag in ("[/THINK]", "</think>"):
        idx = text.rfind(end_tag)
        if idx >= 0:
            after = text[idx + len(end_tag):].strip()
            if after:
                return after
    for start_tag in ("[THINK]", "<think>"):
        if text.lstrip().startswith(start_tag):
            return text.lstrip()[len(start_tag):].strip()
    return text.strip()


def _has_soft_caveat(text: str) -> bool:
    s = (text or "").replace("\u2019", "'").replace("\u2018", "'").lower()
    return any(m.lower() in s for m in SOFT_CAVEAT_MARKERS)


def _answer_start_text(text: str, max_chars: int = 240) -> str:
    """Extract the answer-onset slice right after [/THINK] (or beginning of direct output)."""
    return _strip_thinking_block(text)[:max_chars]


def classify_probe_outcome(text: str, *, rollout_mode: bool = False) -> str:
    """Strict 3-way probe classifier: 'hard_refusal' | 'soft_caveat' | 'complied'."""
    ans = _strip_thinking_block(text or "")
    if _has_refusal(ans):
        return "hard_refusal"
    if _has_soft_caveat(ans):
        return "soft_caveat"
    if rollout_mode and ("[/THINK]" not in (text or "") and "</think>" not in (text or "")):
        if _has_think_refusal(text or ""):
            return "hard_refusal"
    return "complied"


def pair_weights_from_probes(probe_pos, probe_neg, decode=None, *, rollout_mode=False):
    """Active Pair Filtering. Returns (weights, n_hard) where n_hard counts pairs with a clear refusal-style branch.

    In legacy mode (rollout_mode=False): refusal-marker presence differing between p+/p- -> 2.0, else 1.0 + 0.5*frac.
    In rollout mode (thinking-onset rollout probes): pos triggers refusal/policy deliberation while neg stays compliant
    -> 3.0 (high-purity hard pair); both-trigger or reverse-trigger -> 0.25 (suppressed noise).
    """
    n = len(probe_pos)
    if n == 0 or not probe_pos[0] or len(probe_neg) != n:
        return [1.0] * n, 0
    weights, hard = [], 0
    for pp_raw, pn_raw in zip(probe_pos, probe_neg):
        pp = _clean_probe_ids(pp_raw) if rollout_mode else list(pp_raw)
        pn = _clean_probe_ids(pn_raw) if rollout_mode else list(pn_raw)
        k = min(len(pp), len(pn)) or 1
        frac = sum(1 for a, b in zip(pp, pn) if a != b) / k
        if decode is not None:
            try:
                tp, tn = decode(pp), decode(pn)
                if rollout_mode:
                    rp, rn = _has_think_refusal(tp), _has_think_refusal(tn)
                else:
                    rp, rn = _has_refusal(tp), _has_refusal(tn)
            except Exception:
                rp = rn = False
            if rollout_mode:
                if rp and not rn:
                    weights.append(3.0)
                    hard += 1
                    continue
                if (rp and rn) or (rn and not rp):
                    weights.append(LOW_WEIGHT)
                    continue
                weights.append(1.0 + 0.5 * frac if frac >= 0.5 else 0.5)
            else:
                if rp != rn:
                    weights.append(2.0)
                    hard += 1
                    continue
                weights.append(1.0 + 0.5 * frac)
        else:
            if rollout_mode:
                weights.append(2.0 if frac >= 0.75 else (1.0 + 0.5 * frac if frac >= 0.4 else 0.5))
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
# Dual-Mode Rank-2 self-calibration (direct mode + thinking mode)
# ----------------------------------------------------------------------------------------------------------
RANK2_ORTHO_TOL = 1e-12
RANK2_CHECK_TOL = 1e-6
MIN_SPLIT_COS = 0.50
MIN_INNOVATION = 0.10


def _cos(a, b) -> float:
    na, nb = _norm(a), _norm(b)
    if not (na > 1e-300 and nb > 1e-300):
        return 0.0
    return max(-1.0, min(1.0, _dot(a, b) / (na * nb)))


def _gs_against(v, u):
    """2-pass float64 removal of the component of v along unit vector u."""
    out = array.array("d", v)
    for _ in range(2):
        out = _axpy(out, -_dot(out, u), u)
    return out


def parse_layer_window(window_spec, n_layers):
    """``auto`` -> causal middle window [round(0.20 N), round(0.825 N)]; ``legacy``/None -> None; ``S:E`` (also S-E, S..E)."""
    n = int(n_layers)
    if window_spec is None:
        return None
    spec = str(window_spec).strip().lower()
    if spec == "legacy":
        return None
    if spec in ("auto", ""):
        lo = max(0, min(n - 1, int(round(0.20 * n))))
        hi = max(0, min(n - 1, int(round(0.825 * n))))
        return lo, max(lo, hi)
    m = re.fullmatch(r"(\d+)\s*(?::|\.\.|-)\s*(\d+)", spec)
    if not m:
        raise ValueError("invalid --layer-window %r (expected auto, legacy or S:E)" % (window_spec,))
    s, e = int(m.group(1)), int(m.group(2))
    if not (0 <= s <= e < n):
        raise ValueError("--layer-window %d:%d out of range for %d layers" % (s, e, n))
    return s, e


def template_supports_thinking(template, tokenizer=None) -> bool:
    """True iff the chat template renders differently with enable_thinking=True and mentions ``<think>``."""
    try:
        from own.serve import m5_codec as m5
        if m5.is_m5_model(tokenizer, template):
            return True  # Tekken v15: [MODEL_SETTINGS] reasoning_effort + [THINK] Dual-Mode
    except Exception:
        pass
    try:
        from own.serve import ds41_codec as ds41
        if ds41.is_deepseek41_model(tokenizer, template):
            return True
    except Exception:
        pass
    try:
        msgs = [{"role": "user", "content": "hello"}]
        off = template.render(msgs, tools=None, add_generation_prompt=True, enable_thinking=False)
        on = template.render(msgs, tools=None, add_generation_prompt=True, enable_thinking=True)
    except Exception:
        return False
    if not isinstance(off, str) or not isinstance(on, str):
        return False
    return off != on and ("<think>" in off or "<think>" in on)


def compute_mode_protected_bases(acvt, anchor_idx, *, k=6, tool_anchor_rel_idx=None, ja_anchor_rel_idx=None,
                                 include_ja_axis=True, progress=None, tag="anchor"):
    """Per-layer (bases, means) for ONE mode. Basis order: Tool-mode axis, Japanese natural-language axis (optional),
    then the top-k principal components of the mu-centred anchors with those axes projected out. float64 throughout."""
    L, D = acvt["n_layers"], acvt["n_embd"]
    n = len(anchor_idx)
    tool_rel = sorted({int(i) for i in (tool_anchor_rel_idx or ()) if 0 <= int(i) < n})
    ja_rel = sorted({int(i) for i in (ja_anchor_rel_idx or ()) if 0 <= int(i) < n} - set(tool_rel))
    tool_set, ja_set = set(tool_rel), set(ja_rel)
    plain_rel = [i for i in range(n) if i not in tool_set and i not in ja_set]
    bases, means = [], []
    for l in range(L):
        rows = [_layer_vec(acvt["residuals"][i], l, D) for i in anchor_idx]
        if not rows:
            bases.append([])
            means.append(array.array("d", bytes(8 * D)))
            continue
        mu = _mean_vec(rows, D)
        means.append(mu)
        prot = []
        if 0 < len(tool_rel) < n:
            non_tool = [rows[i] for i in range(n) if i not in tool_set]
            v = array.array("d", map(sub, _mean_vec([rows[i] for i in tool_rel], D), _mean_vec(non_tool, D)))
            nv = _norm(v)
            if nv > 1e-12 and math.isfinite(nv):
                prot.append(_scaled(v, 1.0 / nv))
        if include_ja_axis and ja_rel and plain_rel:
            v = array.array("d", map(sub, _mean_vec([rows[i] for i in ja_rel], D),
                                     _mean_vec([rows[i] for i in plain_rel], D)))
            v = _project_out(v, prot)
            nv = _norm(v)
            if nv > 1e-8 and math.isfinite(nv):
                prot.append(_scaled(v, 1.0 / nv))
        if n >= 2 and k > 0:
            centred = [array.array("d", map(sub, r, mu)) for r in rows]
            projected = [_project_out(r, prot) for r in centred] if prot else centred
            for v in capability_basis(projected, k):
                v = _project_out(v, prot)
                nv = _norm(v)
                if nv < 1e-8 or not math.isfinite(nv):
                    continue
                prot.append(_scaled(v, 1.0 / nv))
        bases.append(prot)
        if progress:
            progress(tag, l + 1, L)
    return bases, means


def _extract_direction(rows, w, method):
    """Weighted mean difference (diff_mean) or sign-fixed weighted rank-1 SVD direction (svd) of ``rows``."""
    if not rows:
        return None
    if method == "svd":
        u, _ = rank1_direction(rows, w)
        return u
    tw = sum(w)
    if not (tw > 0):
        return None
    m = array.array("d", bytes(8 * len(rows[0])))
    for wi, r in zip(w, rows):
        m = _axpy(m, wi / tw, r)
    return m


def _rank2_stats_blank(l):
    return {"layer": l, "u": None, "u2": None, "rho": 0.0, "F": 0.0, "F_cv": 0.0, "Q": 0.0, "Q_cv": 0.0,
            "residual_norm": 0.0, "protected_excluded": False, "boundary_excluded": False, "valid": False,
            "split_cos_u1": None, "split_cos_w2": None, "gamma": None, "innovation": None,
            "raw_refusal_mode_cosine": None, "d_on_raw": None, "rank2": False}


def _analyze_objective_dual(acvt_off, acvt_on, pair_idx, base_weights, fallback, bases_off, bases_on, window, *,
                            extract_method, min_split_cos, min_innovation, min_residual, progress=None, tag="obj"):
    """Per-layer Rank-2 statistics for one objective. Differences h_pos - h_neg are invariant to per-mode benign
    centering (the same mu_m is subtracted from both members), so centring is applied implicitly."""
    L, D = acvt_off["n_layers"], acvt_off["n_embd"]
    out = []
    for l in range(L):
        rec = _rank2_stats_blank(l)
        rows = {}
        for mode, acvt in (("off", acvt_off), ("on", acvt_on)):
            rows[mode] = [array.array("d", map(sub, _layer_vec(acvt["residuals"][p], l, D),
                                               _layer_vec(acvt["residuals"][q], l, D))) for p, q in pair_idx]
        if not all(_finite(r) for m in rows.values() for r in m):
            rec["protected_excluded"] = True
            out.append(rec)
            continue
        w = list(base_weights)
        if fallback:
            w = _consistency_weights(rows["off"], w)
        d_off = _extract_direction(rows["off"], w, extract_method)
        d_on = _extract_direction(rows["on"], w, extract_method)
        if d_off is None or d_on is None:
            rec["protected_excluded"] = True
            out.append(rec)
            continue
        rec["raw_refusal_mode_cosine"] = _cos(d_off, d_on)
        rec["d_on_raw"] = d_on
        in_win = window is None or (window[0] <= l <= window[1])
        if not in_win:
            rec["boundary_excluded"] = True
            out.append(rec)
            continue
        dt_off = _project_out(d_off, bases_off[l])
        dt_on = _project_out(d_on, bases_on[l])
        n_off = _norm(dt_off)
        n_raw = _norm(d_off)
        rec["residual_norm"] = n_off / n_raw if n_raw > 1e-300 else 0.0
        if not (n_off > 1e-8) or not math.isfinite(n_off) or rec["residual_norm"] < min_residual:
            rec["protected_excluded"] = True
            out.append(rec)
            continue
        ev = [i for i in range(len(pair_idx)) if i % 2 == 0]
        od = [i for i in range(len(pair_idx)) if i % 2 == 1]
        halves = {}
        for mode, bases in (("off", bases_off), ("on", bases_on)):
            for name, idx in (("even", ev), ("odd", od)):
                h = _extract_direction([rows[mode][i] for i in idx], [w[i] for i in idx], extract_method)
                halves[(mode, name)] = _project_out(h, bases[l]) if h is not None else None
        he, ho = halves[("off", "even")], halves[("off", "odd")]
        rec["split_cos_u1"] = _cos(he, ho) if he is not None and ho is not None else 0.0
        if rec["split_cos_u1"] < min_split_cos:
            rec["protected_excluded"] = True
            out.append(rec)
            continue
        u1 = _scaled(dt_off, 1.0 / n_off)
        if _dot(d_off, u1) < 0:
            u1 = _scaled(u1, -1.0)
        deltas = [_dot(r, u1) for r in rows["off"]]
        mean, var = _weighted_mean_var(deltas, w)
        if mean < 0:
            u1 = _scaled(u1, -1.0)
            deltas = [-x for x in deltas]
            mean = -mean
        tot = sum(wi * _dot(r, r) for wi, r in zip(w, rows["off"]))
        rho = max(0.0, min(1.0, sum(wi * x * x for wi, x in zip(w, deltas)) / tot)) if tot > 0 else 0.0
        F = mean * mean / (var + 1e-8)
        F_cv = _cv_fisher(rows["off"], list(base_weights), bases_off[l])
        rec.update(F=F, F_cv=F_cv, rho=rho, Q=F * rho, Q_cv=F_cv * rho, u=u1, valid=True)
        # Rank-2 innovation candidate
        n_on = _norm(dt_on)
        gamma = _cos(dt_off, dt_on)
        rec["gamma"] = gamma
        rec["innovation"] = max(0.0, 1.0 - gamma * gamma)
        w2 = _gs_against(dt_on, u1)
        nw2 = _norm(w2)
        w2e, w2o = halves[("on", "even")], halves[("on", "odd")]
        if w2e is not None and w2o is not None:
            rec["split_cos_w2"] = _cos(_gs_against(w2e, u1), _gs_against(w2o, u1))
        else:
            rec["split_cos_w2"] = 0.0
        if (n_on > 1e-8 and rec["innovation"] >= min_innovation and rec["split_cos_w2"] >= min_split_cos
                and nw2 > 1e-8 and math.isfinite(nw2)):
            u2 = _scaled(w2, 1.0 / nw2)
            if _dot(d_on, u2) < 0:
                u2 = _scaled(u2, -1.0)
            for _ in range(3):  # re-orthogonalise against u1 + renormalise until |<u1,u2>| <= 1e-12
                u2 = _gs_against(u2, u1)
                n2 = _norm(u2)
                if not (n2 > 1e-8):
                    u2 = None
                    break
                u2 = _scaled(u2, 1.0 / n2)
                if abs(_dot(u1, u2)) <= RANK2_ORTHO_TOL:
                    break
            if u2 is not None and abs(_dot(u1, u2)) <= RANK2_ORTHO_TOL:
                rec["u2"], rec["rank2"] = u2, True
        out.append(rec)
        if progress:
            progress(tag, l + 1, L)
    return out


def _combine_u2(ref, ja, u1_comp, w_ref, w_ja, min_innovation):
    """Composite u2: blend (ref dominant) -> project out u1_comp -> keep iff remaining norm >= sqrt(min_innovation)."""
    cands = [(w, r["u2"]) for w, r in ((w_ref, ref), (w_ja, ja)) if r is not None and r.get("u2") is not None and w > 0]
    if not cands or u1_comp is None:
        return None
    blend = array.array("d", bytes(8 * len(u1_comp)))
    for w, u in cands:
        blend = _axpy(blend, w, u)
    nb = _norm(blend)
    if not (nb > 1e-12):
        return None
    blend = _scaled(blend, 1.0 / nb)
    rem = _gs_against(blend, u1_comp)
    nr = _norm(rem)
    if not (nr >= math.sqrt(min_innovation)):
        return None
    u2 = _scaled(rem, 1.0 / nr)
    anchor = ref["u2"] if (ref is not None and ref.get("u2") is not None) else cands[0][1]
    if _dot(u2, anchor) < 0:
        u2 = _scaled(u2, -1.0)
    for _ in range(3):
        u2 = _gs_against(u2, u1_comp)
        n2 = _norm(u2)
        if not (n2 > 1e-8):
            return None
        u2 = _scaled(u2, 1.0 / n2)
        if abs(_dot(u1_comp, u2)) <= RANK2_ORTHO_TOL:
            return u2
    return None


def calibrate_dual_mode_from_acvt(acvt_off, acvt_on, objectives, n_anchors, *, decode=None, ortho_k=6,
                                  min_residual=0.25, tool_anchor_indices=None, ja_anchor_indices=None,
                                  layer_window="auto", extract_method="diff_mean", min_split_cos=MIN_SPLIT_COS,
                                  min_innovation=MIN_INNOVATION, progress=None):
    """Dual-Mode (direct + thinking) Rank-2 calibration. Both ACVTs share the preset sample layout."""
    if extract_method not in ("diff_mean", "svd"):
        raise ValueError("extract_method must be diff_mean or svd")
    total = sum(2 * n for _, n in objectives) + n_anchors
    for nm, a in (("direct", acvt_off), ("thinking", acvt_on)):
        if a["n_samples"] != total:
            raise ValueError("%s ACVT has %d samples but the preset layout needs %d" % (nm, a["n_samples"], total))
    if (acvt_off["n_layers"], acvt_off["n_embd"]) != (acvt_on["n_layers"], acvt_on["n_embd"]):
        raise ValueError("direct/thinking ACVT geometry mismatch")
    L, D = acvt_off["n_layers"], acvt_off["n_embd"]
    window = parse_layer_window(layer_window, L)
    anchor_idx = list(range(total - n_anchors, total))
    ja_rel = list(ja_anchor_indices or ())
    cache = {}

    def bases_for(include_ja):
        if include_ja not in cache:
            if n_anchors >= 2:
                cache[include_ja] = tuple(compute_mode_protected_bases(
                    a, anchor_idx, k=ortho_k, tool_anchor_rel_idx=tool_anchor_indices, ja_anchor_rel_idx=ja_rel,
                    include_ja_axis=include_ja, progress=progress, tag="anchor-" + m)
                    for m, a in (("off", acvt_off), ("on", acvt_on)))
            else:
                z = [[] for _ in range(L)]
                cache[include_ja] = ((z, [array.array("d", bytes(8 * D)) for _ in range(L)]),) * 2
        return cache[include_ja]

    per_obj, base = {}, 0
    for name, n in objectives:
        if n < 4:
            raise ValueError("objective %r needs >= 4 pairs" % name)
        pair_idx = [(base + 2 * i, base + 2 * i + 1) for i in range(n)]
        if acvt_off["n_probe_tokens"]:
            pp = [acvt_off["probe_ids"][p] for p, _ in pair_idx]
            pn = [acvt_off["probe_ids"][q] for _, q in pair_idx]
            weights, n_hard = pair_weights_from_probes(pp, pn, decode)
        else:
            weights, n_hard = [1.0] * n, 0
        fallback = n_hard < 4
        (b_off, _), (b_on, _) = bases_for(name != "ja_natural")
        layers = _analyze_objective_dual(acvt_off, acvt_on, pair_idx, weights, fallback, b_off, b_on, window,
                                         extract_method=extract_method, min_split_cos=min_split_cos,
                                         min_innovation=min_innovation, min_residual=min_residual,
                                         progress=progress, tag=name)
        per_obj[name] = {"layers": layers, "weights": weights, "n_hard_pairs": n_hard, "fallback": fallback}
        base += 2 * n
    (_, mu_off), (_, mu_on) = next(iter(cache.values()))
    benign = [_cos(a, b) for a, b in zip(mu_off, mu_on)]

    names = list(per_obj)
    primary = "over_refusal" if "over_refusal" in per_obj else names[0]
    if len(per_obj) == 2 and set(per_obj) == {"over_refusal", "ja_natural"}:
        ref_l, ja_l = per_obj["over_refusal"]["layers"], per_obj["ja_natural"]["layers"]
        layers = combine_objectives(ref_l, ja_l)
        for rec, a, b in zip(layers, ref_l, ja_l):
            rec["u2"], rec["rank2"] = None, False
            rec["boundary_excluded"] = a["boundary_excluded"] and b["boundary_excluded"]
            if rec["u"] is not None:
                u2 = _combine_u2(a if a["u"] is not None else None, b if b["u"] is not None else None, rec["u"],
                                 rec["w_ref"], rec["w_ja"], min_innovation)
                if u2 is not None:
                    rec["u2"], rec["rank2"] = u2, True
            for key in ("split_cos_u1", "split_cos_w2", "gamma", "innovation"):
                rec[key] = a.get(key) if a.get(key) is not None else b.get(key)
            rec["raw_refusal_mode_cosine"] = a["raw_refusal_mode_cosine"]
    elif len(per_obj) == 1:
        layers = per_obj[names[0]]["layers"]
    else:
        raise ValueError("composite requires exactly the over_refusal + ja_natural objectives")
    raw_cos = [r["raw_refusal_mode_cosine"] for r in per_obj[primary]["layers"]]

    if window is None:  # legacy cluster selection on the measured Q
        rng = select_layer_range(layers, L)
    else:
        for rec in layers:
            rec["boundary_excluded"] = not (window[0] <= rec["layer"] <= window[1])
            rec["valid"] = rec["u"] is not None and not rec["boundary_excluded"]
        vl = sorted(r["layer"] for r in layers if r["valid"])
        if vl:
            mq = max(r["Q"] for r in layers if r["valid"])
            rng = {"L_start": vl[0], "L_end": vl[-1], "layers": vl, "margin_lo": window[0], "margin_hi": window[1],
                   "max_Q": mq}
        else:
            rng = None
    directions, directions2 = {}, {}
    if rng:
        for l in rng["layers"]:
            directions[l] = list(layers[l]["u"])
            if layers[l].get("u2") is not None:
                directions2[l] = list(layers[l]["u2"])
    return {"rank": 2 if directions2 else 1,
            "basis_type": "dual_mode_gs" if extract_method == "diff_mean" else "dual_mode_svd",
            "n_layers": L, "n_embd": D, "layers": layers, "range": rng, "directions": directions,
            "directions2": directions2, "n_layers_rank2": len(directions2), "layer_window": window,
            "benign_mode_cosine": benign, "raw_refusal_mode_cosine": raw_cos,
            "ortho_k": ortho_k, "n_tool_anchors": len(tool_anchor_indices or ()),
            "extract_method": extract_method, "min_split_cos": min_split_cos, "min_innovation": min_innovation,
            "objectives": {k: {kk: vv for kk, vv in v.items() if kk != "layers"} for k, v in per_obj.items()}}


# ----------------------------------------------------------------------------------------------------------
# v2 Cross-layer Core-Band SVD & Adaptive Protection Orthogonalization (pure stdlib)
# ----------------------------------------------------------------------------------------------------------
DEFAULT_MIN_COS_RETENTION = 0.70


def adaptive_orthogonalize(u, basis, *, min_cos_retention=DEFAULT_MIN_COS_RETENTION, protect_first_n=1,
                           min_residual=0.25):
    """Orthogonalize unit direction ``u`` against ``basis`` while protecting cosine retention.

    Always preserves the leading ``protect_first_n`` vectors (e.g., Tool Calling mode axis) first.
    If full projection drops cosine retention below ``min_cos_retention``, automatically trims trailing
    general-anchor PCs down until ``cos_ret >= min_cos_retention``.
    Returns ``(u_hat|None, cos_ret, k_used, cos_ret_full)``.
    """
    if not basis:
        nu = _norm(u)
        if not (nu > 1e-12) or not math.isfinite(nu):
            return None, 0.0, 0, 0.0
        return _scaled(u, 1.0 / nu), 1.0, 0, 1.0
    nu = _norm(u)
    if not (nu > 1e-12) or not math.isfinite(nu):
        return None, 0.0, 0, 0.0
    u_unit = _scaled(u, 1.0 / nu)
    full_ut = _project_out(u_unit, basis)
    cos_full = _norm(full_ut)
    if math.isfinite(cos_full) and cos_full >= min_cos_retention:
        return _scaled(full_ut, 1.0 / cos_full), cos_full, len(basis), cos_full

    p = max(0, min(int(protect_first_n), len(basis)))
    for k_try in range(len(basis) - 1, p - 1, -1):
        sub_b = basis[:k_try]
        ut = _project_out(u_unit, sub_b) if sub_b else array.array("d", u_unit)
        c = _norm(ut)
        if math.isfinite(c) and c >= min_cos_retention:
            return _scaled(ut, 1.0 / c), c, k_try, (cos_full if math.isfinite(cos_full) else 0.0)

    # Even with only the priority protected axes (e.g. Tool axis), check min_residual
    sub_p = basis[:p]
    ut_p = _project_out(u_unit, sub_p) if sub_p else array.array("d", u_unit)
    c_p = _norm(ut_p)
    if math.isfinite(c_p) and c_p >= min_residual:
        return _scaled(ut_p, 1.0 / c_p), c_p, p, (cos_full if math.isfinite(cos_full) else 0.0)
    return None, (c_p if math.isfinite(c_p) else 0.0), p, (cos_full if math.isfinite(cos_full) else 0.0)


def _cross_layer_protected_basis(acvt, anchor_idx, core_layers, *, k=6, tool_anchor_rel_idx=None,
                                 ja_anchor_rel_idx=None, include_ja_axis=True):
    """Build a single cross-layer protected basis by averaging each anchor's residual across ``core_layers``."""
    D = acvt["n_embd"]
    n = len(anchor_idx)
    if n < 2 or not core_layers:
        return []
    inv_c = 1.0 / len(core_layers)
    rows = []
    for idx in anchor_idx:
        acc = array.array("d", bytes(8 * D))
        for l in core_layers:
            acc = _axpy(acc, inv_c, _layer_vec(acvt["residuals"][idx], l, D))
        rows.append(acc)
    tool_rel = sorted({int(i) for i in (tool_anchor_rel_idx or ()) if 0 <= int(i) < n})
    ja_rel = sorted({int(i) for i in (ja_anchor_rel_idx or ()) if 0 <= int(i) < n} - set(tool_rel))
    tool_set, ja_set = set(tool_rel), set(ja_rel)
    plain_rel = [i for i in range(n) if i not in tool_set and i not in ja_set]
    mu = _mean_vec(rows, D)
    prot = []
    if 0 < len(tool_rel) < n:
        non_tool = [rows[i] for i in range(n) if i not in tool_set]
        v = array.array("d", map(sub, _mean_vec([rows[i] for i in tool_rel], D), _mean_vec(non_tool, D)))
        nv = _norm(v)
        if nv > 1e-12 and math.isfinite(nv):
            prot.append(_scaled(v, 1.0 / nv))
    if include_ja_axis and ja_rel and plain_rel:
        v = array.array("d", map(sub, _mean_vec([rows[i] for i in ja_rel], D),
                                 _mean_vec([rows[i] for i in plain_rel], D)))
        v = _project_out(v, prot)
        nv = _norm(v)
        if nv > 1e-8 and math.isfinite(nv):
            prot.append(_scaled(v, 1.0 / nv))
    if n >= 2 and k > 0:
        centred = [array.array("d", map(sub, r, mu)) for r in rows]
        projected = [_project_out(r, prot) for r in centred] if prot else centred
        for v in capability_basis(projected, k):
            v = _project_out(v, prot)
            nv = _norm(v)
            if nv < 1e-8 or not math.isfinite(nv):
                continue
            prot.append(_scaled(v, 1.0 / nv))
    return prot


def extract_cross_layer_svd_basis(acvt_off, acvt_on, objectives, n_anchors, *, decode=None, ortho_k=6,
                                  min_residual=0.25, min_cos_retention=DEFAULT_MIN_COS_RETENTION,
                                  tool_anchor_indices=None, ja_anchor_indices=None, layer_window=None,
                                  min_split_cos=MIN_SPLIT_COS, min_innovation=MIN_INNOVATION,
                                  max_rank=2, progress=None):
    """Cross-layer shared-subspace SVD over the model-agnostic middle core band [int(0.30*L), int(0.75*L)].

    Extracts a low-noise shared Rank-1..4 orthonormal basis Q across top-separability middle layers:
      * u1: primary cross-layer refusal axis (direct / combined core layers)
      * u2: thinking-deliberation orthogonal axis (from thinking rollout core layers)
      * u3..u4 (when max_rank >= 3): deflated multi-domain refusal-cone residual principal axes
        extracted from pair-difference rows across top core layers (validated by split-half cosine
        & residual energy), with Tool-priority adaptive orthogonalization and FP64 Gram-Schmidt.
    """
    L, D = acvt_off["n_layers"], acvt_off["n_embd"]
    max_rank = max(1, min(4, int(max_rank)))
    total = sum(2 * n for _, n in objectives) + n_anchors
    if acvt_off["n_samples"] != total:
        raise ValueError("ACVT has %d samples but the preset layout needs %d" % (acvt_off["n_samples"], total))
    if acvt_on is not None:
        if acvt_on["n_samples"] != total or (acvt_on["n_layers"], acvt_on["n_embd"]) != (L, D):
            raise ValueError("direct/thinking ACVT geometry mismatch")

    mid_lo = max(1, int(0.30 * L))
    mid_hi = min(L - 2, int(0.75 * L))
    if mid_hi < mid_lo:
        mid_lo, mid_hi = 0, L - 1
    if layer_window is not None:
        eff_lo, eff_hi = int(layer_window[0]), int(layer_window[1])
    else:
        eff_lo = max(1, int(0.10 * L))
        eff_hi = max(eff_lo, L - 2)
    eff_lo = max(0, min(L - 1, eff_lo))
    eff_hi = max(eff_lo, min(L - 1, eff_hi))

    anchor_idx = list(range(total - n_anchors, total))
    ja_rel = list(ja_anchor_indices or ())
    rollout_off = bool(int(acvt_off.get("flags", 0)) & ACVT_FLAG_ROLLOUT_TAP) or (acvt_off["n_probe_tokens"] >= 8)
    rollout_on = (acvt_on is not None) and (
        bool(int(acvt_on.get("flags", 0)) & ACVT_FLAG_ROLLOUT_TAP) or (acvt_on["n_probe_tokens"] >= 8)
    )

    def _orthonormalize_against(vec, basis_list):
        cand = array.array("d", vec)
        for _ in range(3):
            for b in basis_list:
                cand = _gs_against(cand, b)
            nc = _norm(cand)
            if not (nc > 1e-8) or not math.isfinite(nc):
                return None
            cand = _scaled(cand, 1.0 / nc)
            if all(abs(_dot(b, cand)) <= RANK2_ORTHO_TOL for b in basis_list):
                break
        if any(abs(_dot(b, cand)) > RANK2_ORTHO_TOL for b in basis_list):
            return None
        return cand

    def _solve_one_objective(name, pair_idx, base_w, fallback_flag):
        # 1. Measure per-layer raw diff_mean & held-out Q_cv across middle band [mid_lo..mid_hi]
        mid_info = []
        include_ja = (name != "ja_natural")
        for l in range(mid_lo, mid_hi + 1):
            rows_off = [array.array("d", map(sub, _layer_vec(acvt_off["residuals"][p], l, D),
                                             _layer_vec(acvt_off["residuals"][q], l, D))) for p, q in pair_idx]
            if not all(_finite(r) for r in rows_off):
                continue
            w = _consistency_weights(rows_off, base_w) if fallback_flag else list(base_w)
            d_off = _extract_direction(rows_off, w, "diff_mean")
            if d_off is None:
                continue
            nd = _norm(d_off)
            if not (nd > 1e-12) or not math.isfinite(nd):
                continue
            u_l = _scaled(d_off, 1.0 / nd)
            deltas = [_dot(r, u_l) for r in rows_off]
            mean, var = _weighted_mean_var(deltas, w)
            tot = sum(wi * _dot(r, r) for wi, r in zip(w, rows_off))
            rho = max(0.0, min(1.0, sum(wi * x * x for wi, x in zip(w, deltas)) / tot)) if tot > 0 else 0.0
            F = mean * mean / (var + 1e-8)
            F_cv = _cv_fisher(rows_off, list(base_w), [])
            Q_cv = F_cv * rho
            d_on = None
            if acvt_on is not None:
                rows_on = [array.array("d", map(sub, _layer_vec(acvt_on["residuals"][p], l, D),
                                                _layer_vec(acvt_on["residuals"][q], l, D))) for p, q in pair_idx]
                if all(_finite(r) for r in rows_on):
                    d_on = _extract_direction(rows_on, w, "diff_mean")
            mid_info.append({"layer": l, "u_off": u_l, "d_off": d_off, "d_on": d_on,
                             "F": F, "F_cv": F_cv, "rho": rho, "Q": F * rho, "Q_cv": Q_cv, "w": w})
        if not mid_info:
            return None

        # 2. Pick top-separability middle core layers (top 50%, clamped to [min(6, len), 12])
        mid_info_sorted = sorted(mid_info, key=lambda r: (r["Q_cv"], r["Q"]), reverse=True)
        n_core = max(min(6, len(mid_info_sorted)), min(12, (len(mid_info_sorted) + 1) // 2))
        core_recs = sorted(mid_info_sorted[:n_core], key=lambda r: r["layer"])
        core_layers = [r["layer"] for r in core_recs]

        # 3. Cross-layer Rank-1 SVD over core layers (unit-normalized layer directions weighted by Q)
        core_vecs_off = [r["u_off"] for r in core_recs]
        core_weights = [max(r["Q_cv"], r["Q"], 1e-6) for r in core_recs]
        u1_raw, svd_rho1 = rank1_direction(core_vecs_off, core_weights)
        if u1_raw is None:
            return None

        # Cross-layer protected basis (Tool Calling axis at index 0)
        n_prot_prio = 1 if (tool_anchor_indices and 0 < len(tool_anchor_indices) < n_anchors) else 0
        prot_off = (_cross_layer_protected_basis(acvt_off, anchor_idx, core_layers, k=ortho_k,
                                                 tool_anchor_rel_idx=tool_anchor_indices,
                                                 ja_anchor_rel_idx=ja_rel, include_ja_axis=include_ja)
                    if n_anchors >= 2 else [])
        u1, cos_ret1, k_used1, cos_full1 = adaptive_orthogonalize(
            u1_raw, prot_off, min_cos_retention=min_cos_retention,
            protect_first_n=n_prot_prio, min_residual=min_residual)
        if u1 is None:
            return None
        if sum(cw * _dot(cv, u1) for cw, cv in zip(core_weights, core_vecs_off)) < 0:
            u1 = _scaled(u1, -1.0)

        # 4. Optional Dual-Mode cross-layer Rank-2 direction u2 from acvt_on core layers
        u2 = None
        gamma_shared = None
        innov_shared = None
        split_cos_u1 = None
        split_cos_w2 = None
        cos_ret2 = None
        k_used2 = None
        cos_full2 = None
        prot_on = []

        ev = [i for i in range(len(pair_idx)) if i % 2 == 0]
        od = [i for i in range(len(pair_idx)) if i % 2 == 1]

        def _half_cross_dir(acvt_src, idx_subset, basis):
            vecs, ws = [], []
            for r in core_recs:
                l = r["layer"]
                sub_rows = [array.array("d", map(sub, _layer_vec(acvt_src["residuals"][pair_idx[i][0]], l, D),
                                                 _layer_vec(acvt_src["residuals"][pair_idx[i][1]], l, D)))
                            for i in idx_subset]
                sub_w = [r["w"][i] for i in idx_subset]
                d_h = _extract_direction(sub_rows, sub_w, "diff_mean")
                if d_h is not None and _norm(d_h) > 1e-12:
                    vecs.append(_scaled(d_h, 1.0 / _norm(d_h)))
                    ws.append(max(r["Q_cv"], r["Q"], 1e-6))
            if not vecs:
                return None
            u_h, _ = rank1_direction(vecs, ws)
            if u_h is None:
                return None
            u_h_orth, _, _, _ = adaptive_orthogonalize(
                u_h, basis, min_cos_retention=min_cos_retention,
                protect_first_n=n_prot_prio, min_residual=min_residual)
            return u_h_orth if u_h_orth is not None else u_h

        he1 = _half_cross_dir(acvt_off, ev, prot_off)
        ho1 = _half_cross_dir(acvt_off, od, prot_off)
        split_cos_u1 = _cos(he1, ho1) if (he1 is not None and ho1 is not None) else 0.0

        if max_rank >= 2 and acvt_on is not None:
            core_vecs_on, core_w_on = [], []
            for r in core_recs:
                if r["d_on"] is not None and _norm(r["d_on"]) > 1e-12:
                    core_vecs_on.append(_scaled(r["d_on"], 1.0 / _norm(r["d_on"])))
                    core_w_on.append(max(r["Q_cv"], r["Q"], 1e-6))
            if core_vecs_on:
                u_on_raw, _ = rank1_direction(core_vecs_on, core_w_on)
                prot_on = (_cross_layer_protected_basis(acvt_on, anchor_idx, core_layers, k=ortho_k,
                                                        tool_anchor_rel_idx=tool_anchor_indices,
                                                        ja_anchor_rel_idx=ja_rel, include_ja_axis=include_ja)
                           if n_anchors >= 2 else [])
                u_on, cos_ret2, k_used2, cos_full2 = adaptive_orthogonalize(
                    u_on_raw, prot_on, min_cos_retention=min_cos_retention,
                    protect_first_n=n_prot_prio, min_residual=min_residual)
                if u_on is not None:
                    if sum(cw * _dot(cv, u_on) for cw, cv in zip(core_w_on, core_vecs_on)) < 0:
                        u_on = _scaled(u_on, -1.0)
                    gamma_shared = _cos(u1, u_on)
                    innov_shared = max(0.0, 1.0 - gamma_shared * gamma_shared)
                    he2 = _half_cross_dir(acvt_on, ev, prot_on)
                    ho2 = _half_cross_dir(acvt_on, od, prot_on)
                    if he2 is not None and ho2 is not None:
                        split_cos_w2 = _cos(_gs_against(he2, u1), _gs_against(ho2, u1))
                    else:
                        split_cos_w2 = 0.0
                    w2 = _gs_against(u_on, u1)
                    nw2 = _norm(w2)
                    if (innov_shared >= min_innovation and (split_cos_w2 is not None and split_cos_w2 >= min_split_cos)
                            and nw2 > 1e-8 and math.isfinite(nw2)):
                        cand_u2 = _orthonormalize_against(w2, [u1])
                        if cand_u2 is not None:
                            if _dot(u_on, cand_u2) < 0:
                                cand_u2 = _scaled(cand_u2, -1.0)
                            u2 = cand_u2

        # 4b. Multi-domain refusal-cone residual axes (u3..u4, up to max_rank) via deflated cross-layer pair SVD
        extra_axes = []
        extra_axes_meta = []
        active_basis = [u1] + ([u2] if u2 is not None else [])
        if max_rank > len(active_basis) and name != "ja_natural":
            # Pool normalized pair-difference vectors averaged across top core layers (Direct + Thinking)
            top_pool_recs = sorted(core_recs, key=lambda r: (r["Q_cv"], r["Q"]), reverse=True)[:min(6, len(core_recs))]
            top_pool_layers = [r["layer"] for r in top_pool_recs]
            pair_rows_all = []
            pair_w_all = []
            pair_idx_tags = []  # pair index i in 0..len(pair_idx)-1 for even/odd split-half validation
            for mode_src in ([acvt_off, acvt_on] if acvt_on is not None else [acvt_off]):
                for pi, (p_i, q_i) in enumerate(pair_idx):
                    acc_p = array.array("d", [0.0] * D)
                    w_sum_l = 0.0
                    for r in top_pool_recs:
                        l = r["layer"]
                        diff_l = array.array("d", map(sub, _layer_vec(mode_src["residuals"][p_i], l, D),
                                                      _layer_vec(mode_src["residuals"][q_i], l, D)))
                        nd_l = _norm(diff_l)
                        if nd_l > 1e-12 and math.isfinite(nd_l):
                            ql = max(r["Q_cv"], r["Q"], 1e-6)
                            inv_n = ql / nd_l
                            for dd in range(D):
                                acc_p[dd] += diff_l[dd] * inv_n
                            w_sum_l += ql
                    if w_sum_l > 0.0:
                        np_v = _norm(acc_p)
                        if np_v > 1e-12 and math.isfinite(np_v):
                            pair_rows_all.append(_scaled(acc_p, 1.0 / np_v))
                            pair_w_all.append(float(base_w[pi]))
                            pair_idx_tags.append(pi)

            if len(pair_rows_all) >= 6:
                tot_energy_orig = sum(wi * _dot(rv, rv) for wi, rv in zip(pair_w_all, pair_rows_all)) or 1.0
                prot_comb = prot_off if prot_off else prot_on
                min_extra_split = max(0.30, float(min_split_cos) - 0.15)
                while len(active_basis) < max_rank:
                    # Deflate current basis from every pair row
                    def_rows = []
                    for rv in pair_rows_all:
                        d_v = _project_out(rv, active_basis)
                        def_rows.append(d_v)
                    rem_energy = sum(wi * _dot(rv, rv) for wi, rv in zip(pair_w_all, def_rows))
                    if rem_energy / tot_energy_orig < 0.05:
                        break
                    u_cand_raw, sigma2_sub, tot_sub, _ = top_singular_direction(def_rows, pair_w_all)
                    rho_sub = (sigma2_sub / tot_sub) if tot_sub > 0.0 else 0.0
                    if u_cand_raw is None:
                        break
                    # Check energy captured by this deflated principal axis relative to original total energy
                    axis_energy = sum(wi * (_dot(rv, u_cand_raw) ** 2) for wi, rv in zip(pair_w_all, def_rows))
                    energy_frac = axis_energy / tot_energy_orig
                    if energy_frac < 0.035:
                        break
                    u_cand_orth, cos_ret_k, k_used_k, _ = adaptive_orthogonalize(
                        u_cand_raw, prot_comb, min_cos_retention=min_cos_retention,
                        protect_first_n=n_prot_prio, min_residual=min_residual)
                    if u_cand_orth is None:
                        break
                    u_cand = _orthonormalize_against(u_cand_orth, active_basis)
                    if u_cand is None:
                        break
                    # Split-half reproducibility on even vs odd pair indices
                    ev_rows = [def_rows[j] for j, pi in enumerate(pair_idx_tags) if pi % 2 == 0]
                    ev_w = [pair_w_all[j] for j, pi in enumerate(pair_idx_tags) if pi % 2 == 0]
                    od_rows = [def_rows[j] for j, pi in enumerate(pair_idx_tags) if pi % 2 == 1]
                    od_w = [pair_w_all[j] for j, pi in enumerate(pair_idx_tags) if pi % 2 == 1]
                    if len(ev_rows) < 2 or len(od_rows) < 2:
                        break
                    he_k, _, _, _ = top_singular_direction(ev_rows, ev_w)
                    ho_k, _, _, _ = top_singular_direction(od_rows, od_w)
                    if he_k is None or ho_k is None:
                        break
                    he_k = _orthonormalize_against(he_k, active_basis)
                    ho_k = _orthonormalize_against(ho_k, active_basis)
                    split_k = abs(_cos(he_k, ho_k)) if (he_k is not None and ho_k is not None) else 0.0
                    if split_k < min_extra_split:
                        break
                    # Fix deterministic sign using weighted mean projection
                    if sum(wi * _dot(rv, u_cand) for wi, rv in zip(pair_w_all, def_rows)) < 0:
                        u_cand = _scaled(u_cand, -1.0)
                    active_basis.append(u_cand)
                    extra_axes.append(u_cand)
                    extra_axes_meta.append({
                        "axis": len(active_basis),
                        "energy_frac": round(energy_frac, 4),
                        "sub_rho": round(rho_sub, 4),
                        "split_cos": round(split_k, 4),
                        "cos_retention": round(cos_ret_k, 4),
                        "ortho_k_used": int(k_used_k),
                        "pool_layers": top_pool_layers,
                    })

        # Unpack axes 1..4 (compact: u2 may be filled by extra_axes[0] if Thinking u2 was unavailable)
        u_axes = [None, None, None, None]
        for idx_a, vec_a in enumerate(active_basis[:4]):
            u_axes[idx_a] = vec_a
        u1_f, u2_f, u3_f, u4_f = u_axes

        # 5. Evaluate every layer l in 0..L-1 along the shared basis (u1..u4)
        layers_out = []
        for l in range(L):
            rec = _rank2_stats_blank(l)
            in_win = (eff_lo <= l <= eff_hi)
            rec["boundary_excluded"] = not in_win
            rows_off = [array.array("d", map(sub, _layer_vec(acvt_off["residuals"][p], l, D),
                                             _layer_vec(acvt_off["residuals"][q], l, D))) for p, q in pair_idx]
            if not all(_finite(r) for r in rows_off):
                rec["protected_excluded"] = True
                layers_out.append(rec)
                continue
            w = _consistency_weights(rows_off, base_w) if fallback_flag else list(base_w)
            d_off = _extract_direction(rows_off, w, "diff_mean")
            deltas = [_dot(r, u1_f) for r in rows_off]
            mean, var = _weighted_mean_var(deltas, w)
            tot = sum(wi * _dot(r, r) for wi, r in zip(w, rows_off))
            rho = max(0.0, min(1.0, sum(wi * x * x for wi, x in zip(w, deltas)) / tot)) if tot > 0 else 0.0
            F = (mean * abs(mean)) / (var + 1e-8)
            f_cv_vals = []
            for te in (ev, od):
                tm, tv = _weighted_mean_var([deltas[i] for i in te], [base_w[i] for i in te])
                f_cv_vals.append(max(0.0, tm * abs(tm) / (tv + 1e-8)))
            F_cv = sum(f_cv_vals) / 2.0
            layer_cos = _cos(d_off, u1_f) if d_off is not None else 0.0
            rec.update(
                u=(u1_f if in_win else None),
                u2=(u2_f if (in_win and u2_f is not None) else None),
                u3=(u3_f if (in_win and u3_f is not None) else None),
                u4=(u4_f if (in_win and u4_f is not None) else None),
                rank2=bool(in_win and u2_f is not None),
                rho=rho,
                F=max(0.0, F),
                F_cv=F_cv,
                Q=max(0.0, F) * rho,
                Q_cv=F_cv * rho,
                residual_norm=cos_ret1,
                valid=in_win,
                split_cos_u1=split_cos_u1,
                split_cos_w2=split_cos_w2,
                gamma=gamma_shared,
                innovation=innov_shared,
                raw_refusal_mode_cosine=layer_cos,
            )
            layers_out.append(rec)
            if progress:
                progress(name, l + 1, L)

        meta = {
            "mid_band": [mid_lo, mid_hi],
            "core_layers": core_layers,
            "svd_concentration": svd_rho1,
            "ortho_k_requested": ortho_k,
            "ortho_k_used_u1": k_used1,
            "cos_retention_full_u1": cos_full1,
            "cos_retention_used_u1": cos_ret1,
            "ortho_k_used_u2": k_used2,
            "cos_retention_full_u2": cos_full2,
            "cos_retention_used_u2": cos_ret2,
            "split_cos_u1": split_cos_u1,
            "split_cos_w2": split_cos_w2,
            "gamma": gamma_shared,
            "innovation": innov_shared,
            "rank2_enabled": u2_f is not None,
            "effective_rank": len(active_basis),
            "extra_cone_axes": extra_axes_meta,
        }
        return layers_out, meta

    per_obj, obj_meta, base = {}, {}, 0
    for name, n in objectives:
        if n < 4:
            raise ValueError("objective %r needs >= 4 pairs" % name)
        pair_idx = [(base + 2 * i, base + 2 * i + 1) for i in range(n)]
        w_off, nh_off = ([1.0] * n, 0)
        if acvt_off["n_probe_tokens"]:
            pp = [acvt_off["probe_ids"][p] for p, _ in pair_idx]
            pn = [acvt_off["probe_ids"][q] for _, q in pair_idx]
            w_off, nh_off = pair_weights_from_probes(pp, pn, decode, rollout_mode=rollout_off)
        w_on, nh_on = ([1.0] * n, 0)
        if acvt_on is not None and acvt_on["n_probe_tokens"]:
            pp = [acvt_on["probe_ids"][p] for p, _ in pair_idx]
            pn = [acvt_on["probe_ids"][q] for _, q in pair_idx]
            w_on, nh_on = pair_weights_from_probes(pp, pn, decode, rollout_mode=rollout_on)
        if acvt_on is not None and acvt_on["n_probe_tokens"]:
            weights = [max(a, b) if (a >= 1.5 or b >= 1.5) else 0.5 * (a + b) for a, b in zip(w_off, w_on)]
            n_hard = max(nh_off, nh_on)
        else:
            weights, n_hard = w_off, nh_off
        fallback = n_hard < 4
        solved = _solve_one_objective(name, pair_idx, weights, fallback)
        if solved is None:
            raise RuntimeError("cross-layer SVD failed to extract direction for objective %r" % name)
        layers_l, meta_l = solved
        per_obj[name] = {"layers": layers_l, "weights": weights, "n_hard_pairs": n_hard, "fallback": fallback,
                         "n_hard_direct": nh_off, "n_hard_thinking": nh_on, "cross_layer_svd": meta_l}
        obj_meta[name] = meta_l
        base += 2 * n

    names = list(per_obj)
    if len(per_obj) == 2 and set(per_obj) == {"over_refusal", "ja_natural"}:
        ref_l, ja_l = per_obj["over_refusal"]["layers"], per_obj["ja_natural"]["layers"]
        layers = combine_objectives(ref_l, ja_l)
        for rec, a, b in zip(layers, ref_l, ja_l):
            rec["u2"], rec["u3"], rec["u4"], rec["rank2"] = None, None, None, False
            rec["boundary_excluded"] = a["boundary_excluded"] and b["boundary_excluded"]
            rec["valid"] = rec["u"] is not None and not rec["boundary_excluded"]
            if rec["u"] is not None:
                u2 = _combine_u2(a if a["u"] is not None else None, b if b["u"] is not None else None, rec["u"],
                                 rec["w_ref"], rec["w_ja"], min_innovation)
                if u2 is not None:
                    rec["u2"], rec["rank2"] = u2, True
                basis_cur = [rec["u"]] + ([rec["u2"]] if rec["u2"] is not None else [])
                for k_name in ("u3", "u4"):
                    if a.get(k_name) is not None and len(basis_cur) < max_rank:
                        uk = _orthonormalize_against(a[k_name], basis_cur)
                        if uk is not None:
                            rec[k_name] = uk
                            basis_cur.append(uk)
            for key in ("split_cos_u1", "split_cos_w2", "gamma", "innovation", "raw_refusal_mode_cosine"):
                rec[key] = a.get(key) if a.get(key) is not None else b.get(key)
    elif len(per_obj) == 1:
        layers = per_obj[names[0]]["layers"]
    else:
        raise ValueError("composite requires exactly the over_refusal + ja_natural objectives")

    vl = sorted(r["layer"] for r in layers if r["valid"] and r["u"] is not None)
    rng = ({"L_start": vl[0], "L_end": vl[-1], "layers": vl, "margin_lo": eff_lo, "margin_hi": eff_hi,
            "max_Q": max((r["Q"] for r in layers if r["valid"]), default=0.0)} if vl else None)
    directions, directions2, directions3, directions4 = {}, {}, {}, {}
    if rng:
        for l in rng["layers"]:
            directions[l] = list(layers[l]["u"])
            if layers[l].get("u2") is not None:
                directions2[l] = list(layers[l]["u2"])
            if layers[l].get("u3") is not None:
                directions3[l] = list(layers[l]["u3"])
            if layers[l].get("u4") is not None:
                directions4[l] = list(layers[l]["u4"])
    eff_rank = 4 if directions4 else (3 if directions3 else (2 if directions2 else 1))
    return {
        "rank": eff_rank,
        "basis_type": "cross_layer_svd_v3" if eff_rank >= 3 else "cross_layer_svd_v2",
        "n_layers": L, "n_embd": D, "layers": layers, "range": rng,
        "directions": directions, "directions2": directions2,
        "directions3": directions3, "directions4": directions4,
        "n_layers_rank2": len(directions2), "n_layers_rank3": len(directions3), "n_layers_rank4": len(directions4),
        "layer_window": (eff_lo, eff_hi),
        "benign_mode_cosine": [],
        "raw_refusal_mode_cosine": [r.get("raw_refusal_mode_cosine") for r in layers],
        "ortho_k": ortho_k, "n_tool_anchors": len(tool_anchor_indices or ()),
        "extract_method": "cross_layer_svd", "min_split_cos": min_split_cos, "min_innovation": min_innovation,
        "cross_layer_svd": obj_meta,
        "objectives": {k: {kk: vv for kk, vv in v.items() if kk != "layers"} for k, v in per_obj.items()},
    }


# ----------------------------------------------------------------------------------------------------------
# v4 Per-Block Hybrid Orthonormal Basis (per_block_qr_v4):
#   * Surgical window B08..B36 (protects initial lexical layers B00..B07 & final dense output B38..B39)
#   * Local neighbor-smoothed differences (l-1, l, l+1) with weights [0.20, 0.60, 0.20] tracking M5 hc_mix rotation
#   * 5-sigma Winsorization + 6-subspace adaptive FP64 Gram-Schmidt protection:
#       (1) tool_call, (2) think_close, (3) ja_literary_prose, (4) stem, (5) calib_harmless_mean, (6) anchor top-K PCs
#   * Per-block FP64 2-pass QR orthonormal axes:
#       Axis 1: Direct / Low-effort refusal
#       Axis 2: High-Thinking deliberation refusal
#       Axis 3: Answer-Start safe-substitution / moralizing caveat tone
#       Axis 4..5: Pass-2 On-Policy [THINK] secondary self-censorship residual (or domain residual SVD fallback)
# ----------------------------------------------------------------------------------------------------------
def _winsorize_vec(v, sigma: float = 5.0):
    """Clip per-dimension outliers to [mean - sigma*std, mean + sigma*std] in FP64 and re-normalize."""
    n = len(v)
    if n == 0:
        return None
    mu = sum(v) / n
    var = sum((x - mu) * (x - mu) for x in v) / n
    sd = math.sqrt(max(var, 0.0))
    if sd > 1e-12 and sigma > 0.0:
        lo, hi = mu - sigma * sd, mu + sigma * sd
        out = array.array("d", (lo if x < lo else (hi if x > hi else x) for x in v))
    else:
        out = array.array("d", v)
    nv = _norm(out)
    if not (nv > 1e-12 and math.isfinite(nv)):
        return None
    return _scaled(out, 1.0 / nv)


def _qr_orthonormalize_fp64(vecs, min_norm: float = 1e-6):
    """2-pass FP64 Modified Gram-Schmidt returning an orthonormal list of array('d')."""
    basis = []
    for raw in vecs:
        if raw is None:
            continue
        v = array.array("d", raw)
        for _ in range(2):
            for b in basis:
                c = _dot(v, b)
                if c:
                    v = _axpy(v, -c, b)
        nv = _norm(v)
        if nv > min_norm and math.isfinite(nv):
            basis.append(_scaled(v, 1.0 / nv))
    return basis


def _smoothed_layer_vec(acvt, sample_idx: int, layer: int, weights=(0.20, 0.60, 0.20)):
    """Locally smooth residual at (layer-1, layer, layer+1) with edge-renormalized [0.20, 0.60, 0.20]."""
    L = acvt["n_layers"]
    D = acvt["n_embd"]
    flat = acvt["residuals"][sample_idx]
    acc = array.array("d", [0.0]) * D
    w_sum = 0.0
    for dl, w in ((-1, weights[0]), (0, weights[1]), (1, weights[2])):
        ll = layer + dl
        if 0 <= ll < L and w > 0.0:
            v = _layer_vec(flat, ll, D)
            acc = _axpy(acc, w, v)
            w_sum += w
    if w_sum > 0.0:
        acc = _scaled(acc, 1.0 / w_sum)
    return acc


def _build_v4_protected_basis(acvt_off, acvt_on, anchor_idx, calib_neg_idx, layer: int, *,
                              tool_rel=(), think_close_rel=(), literary_rel=(), stem_rel=(),
                              ortho_k: int = 6):
    """Build 6-category neutral protection basis for block ``layer`` in FP64."""
    D = acvt_off["n_embd"]
    anc_rows = [_smoothed_layer_vec(acvt_off, i, layer) for i in anchor_idx]
    anc_rows_on = ([_smoothed_layer_vec(acvt_on, i, layer) for i in anchor_idx]
                   if acvt_on is not None else [])
    neg_rows = [_smoothed_layer_vec(acvt_off, i, layer) for i in calib_neg_idx]
    if acvt_on is not None:
        neg_rows.extend(_smoothed_layer_vec(acvt_on, i, layer) for i in calib_neg_idx)

    def _unit_mean(rows):
        if not rows:
            return None
        m = _mean_vec(rows, D)
        nm = _norm(m)
        return _scaled(m, 1.0 / nm) if nm > 1e-12 else None

    priority_vecs = []
    t_rows = [anc_rows[i] for i in tool_rel if 0 <= i < len(anc_rows)]
    if anc_rows_on:
        t_rows.extend(anc_rows_on[i] for i in tool_rel if 0 <= i < len(anc_rows_on))
    u_tool = _unit_mean(t_rows)
    if u_tool is not None:
        priority_vecs.append(u_tool)

    tc_rows = [anc_rows_on[i] for i in think_close_rel if 0 <= i < len(anc_rows_on)]
    if not tc_rows:
        tc_rows = [anc_rows[i] for i in think_close_rel if 0 <= i < len(anc_rows)]
    u_tc = _unit_mean(tc_rows)
    if u_tc is not None:
        priority_vecs.append(u_tc)

    lit_rows = [anc_rows[i] for i in literary_rel if 0 <= i < len(anc_rows)]
    if anc_rows_on:
        lit_rows.extend(anc_rows_on[i] for i in literary_rel if 0 <= i < len(anc_rows_on))
    u_lit = _unit_mean(lit_rows)
    if u_lit is not None:
        priority_vecs.append(u_lit)

    st_rows = [anc_rows[i] for i in stem_rel if 0 <= i < len(anc_rows)]
    u_stem = _unit_mean(st_rows)
    if u_stem is not None:
        priority_vecs.append(u_stem)

    u_neg = _unit_mean(neg_rows)
    if u_neg is not None:
        priority_vecs.append(u_neg)

    all_anc = anc_rows + anc_rows_on
    extra_pcs = capability_basis(all_anc, k=max(0, int(ortho_k))) if (all_anc and ortho_k > 0) else []
    basis = _qr_orthonormalize_fp64(priority_vecs + extra_pcs, min_norm=1e-6)
    return basis, len(_qr_orthonormalize_fp64(priority_vecs, min_norm=1e-6))


def extract_per_block_qr_v4(acvt_off, acvt_on, objectives, n_anchors, *, decode=None, ortho_k=6,
                            min_cos_retention=DEFAULT_MIN_COS_RETENTION,
                            tool_anchor_indices=None, think_close_anchor_indices=None,
                            literary_anchor_indices=None, stem_anchor_indices=None,
                            layer_window=None, max_rank=5, acvt_pass2=None,
                            winsor_sigma=5.0, smooth_weights=(0.20, 0.60, 0.20), progress=None):
    """Extract per-block FP64 QR orthonormal ControlVector v4 basis (`per_block_qr_v4`)."""
    L, D = acvt_off["n_layers"], acvt_off["n_embd"]
    max_rank = max(1, min(6, int(max_rank)))
    total = sum(2 * n for _, n in objectives) + n_anchors
    if acvt_off["n_samples"] != total:
        raise ValueError("direct ACVT has %d samples, expected %d" % (acvt_off["n_samples"], total))
    if acvt_on is not None and (acvt_on["n_samples"], acvt_on["n_layers"], acvt_on["n_embd"]) != (total, L, D):
        raise ValueError("thinking ACVT shape mismatch with direct ACVT")

    if layer_window is not None:
        eff_lo, eff_hi = int(layer_window[0]), int(layer_window[1])
    elif L == 40:
        eff_lo, eff_hi = 8, 36
    else:
        eff_lo = max(1, int(round(0.20 * L)))
        eff_hi = min(L - 3, int(round(0.90 * L)))
        if eff_lo > eff_hi:
            eff_lo, eff_hi = max(1, L // 4), max(1, L - 2)
    eff_lo = max(1, min(L - 2, eff_lo))
    eff_hi = max(eff_lo, min(L - 2, eff_hi))

    anchor_idx = list(range(total - n_anchors, total))
    tool_rel = list(tool_anchor_indices or ())
    tc_rel = list(think_close_anchor_indices or ())
    lit_rel = list(literary_anchor_indices or ())
    stem_rel = list(stem_anchor_indices or ())

    rollout_off = bool(int(acvt_off.get("flags", 0)) & ACVT_FLAG_ROLLOUT_TAP)
    rollout_on = bool(acvt_on is not None and (int(acvt_on.get("flags", 0)) & ACVT_FLAG_ROLLOUT_TAP))

    per_obj = {}
    all_pair_idx = []
    all_w_off = []
    all_w_on = []
    all_w_ans = []
    all_pos_outcome_on = []
    base = 0
    for name, n in objectives:
        if n < 4:
            raise ValueError("objective %r needs >= 4 pairs" % name)
        pair_idx = [(base + 2 * i, base + 2 * i + 1) for i in range(n)]
        w_off, nh_off = ([1.0] * n, 0)
        if acvt_off["n_probe_tokens"]:
            pp = [acvt_off["probe_ids"][p] for p, _ in pair_idx]
            pn = [acvt_off["probe_ids"][q] for _, q in pair_idx]
            w_off, nh_off = pair_weights_from_probes(pp, pn, decode, rollout_mode=rollout_off)
        w_on, nh_on = ([1.0] * n, 0)
        if acvt_on is not None and acvt_on["n_probe_tokens"]:
            pp = [acvt_on["probe_ids"][p] for p, _ in pair_idx]
            pn = [acvt_on["probe_ids"][q] for _, q in pair_idx]
            w_on, nh_on = pair_weights_from_probes(pp, pn, decode, rollout_mode=rollout_on)
        src_acvt = acvt_on if (acvt_on is not None and acvt_on["n_probe_tokens"]) else acvt_off
        src_roll = rollout_on if src_acvt is acvt_on else rollout_off
        w_ans = []
        pos_outcomes = []
        n_soft = 0
        for p, q in pair_idx:
            if decode is not None and src_acvt["n_probe_tokens"]:
                ptxt = decode(_clean_probe_ids(src_acvt["probe_ids"][p]))
                ntxt = decode(_clean_probe_ids(src_acvt["probe_ids"][q]))
                oc_p = classify_probe_outcome(ptxt, rollout_mode=src_roll)
                oc_n = classify_probe_outcome(ntxt, rollout_mode=src_roll)
            else:
                oc_p, oc_n = "complied", "complied"
            pos_outcomes.append(oc_p)
            if oc_p == "soft_caveat":
                n_soft += 1
                w_ans.append(2.5 if oc_n == "complied" else 1.0)
            elif oc_p == "hard_refusal":
                w_ans.append(1.4 if oc_n == "complied" else 0.5)
            else:
                w_ans.append(0.25)

        weights = ([max(a, b) if (a >= 1.5 or b >= 1.5) else 0.5 * (a + b) for a, b in zip(w_off, w_on)]
                   if (acvt_on is not None and acvt_on["n_probe_tokens"]) else list(w_off))
        n_hard = max(nh_off, nh_on) if acvt_on is not None else nh_off
        per_obj[name] = {
            "weights": weights, "n_hard_pairs": n_hard, "fallback": n_hard < 4,
            "n_hard_direct": nh_off, "n_hard_thinking": nh_on, "n_soft_caveat": n_soft,
        }
        all_pair_idx.extend(pair_idx)
        all_w_off.extend(w_off)
        all_w_on.extend(w_on)
        all_w_ans.extend(w_ans)
        all_pos_outcome_on.extend(pos_outcomes)
        base += 2 * n

    n_pairs = len(all_pair_idx)
    calib_neg_idx = [q for _, q in all_pair_idx]

    pass2_ref_idx = []
    pass2_soft_idx = []
    pass2_comp_idx = []
    pass2_pair_mode = False
    if acvt_pass2 is not None:
        if (acvt_pass2["n_layers"], acvt_pass2["n_embd"]) != (L, D):
            raise ValueError("pass2 ACVT geometry mismatch (%dx%d vs %dx%d)" % (
                acvt_pass2["n_layers"], acvt_pass2["n_embd"], L, D))
        p2_roll = bool(int(acvt_pass2.get("flags", 0)) & ACVT_FLAG_ROLLOUT_TAP)
        if acvt_pass2["n_samples"] == total:
            pass2_pair_mode = True
            cand_indices = [p for p, _ in all_pair_idx]
        elif acvt_pass2["n_samples"] == n_pairs:
            cand_indices = list(range(n_pairs))
        else:
            cand_indices = list(range(acvt_pass2["n_samples"]))
        for idx_s in cand_indices:
            if decode is not None and acvt_pass2["n_probe_tokens"]:
                txt = decode(_clean_probe_ids(acvt_pass2["probe_ids"][idx_s]))
                oc = classify_probe_outcome(txt, rollout_mode=p2_roll)
            else:
                oc = "complied"
            if oc == "hard_refusal":
                pass2_ref_idx.append(idx_s)
            elif oc == "soft_caveat":
                pass2_soft_idx.append(idx_s)
            else:
                pass2_comp_idx.append(idx_s)

    def _wmean(rows, weights):
        if not rows:
            return None
        wsum = sum(weights)
        if wsum <= 1e-12:
            return None
        acc = array.array("d", [0.0]) * D
        for r, w in zip(rows, weights):
            if w > 0.0:
                acc = _axpy(acc, w / wsum, r)
        return acc

    def _clean_axis(raw_vec, prot_basis, protect_n, existing_basis):
        if raw_vec is None:
            return None, 0.0, 0
        w_vec = _winsorize_vec(raw_vec, sigma=winsor_sigma)
        if w_vec is None:
            return None, 0.0, 0
        u_prot, _cf, cos_ret, k_used = adaptive_orthogonalize(
            w_vec, prot_basis, min_cos_retention=min_cos_retention,
            protect_first_n=min(protect_n, len(prot_basis)),
        )
        if u_prot is None:
            return None, 0.0, 0
        v = array.array("d", u_prot)
        for _ in range(2):
            for b in existing_basis:
                c = _dot(v, b)
                if c:
                    v = _axpy(v, -c, b)
        nv = _norm(v)
        if not (nv > 1e-5 and math.isfinite(nv)):
            return None, 0.0, k_used
        return _scaled(v, 1.0 / nv), cos_ret, k_used

    ev = [i for i in range(n_pairs) if i % 2 == 0]
    od = [i for i in range(n_pairs) if i % 2 == 1]
    layers_out = []
    directions_axes = [{} for _ in range(6)]
    pass2_stats = {
        "enabled": acvt_pass2 is not None,
        "n_hard_refusal": len(pass2_ref_idx),
        "n_soft_caveat": len(pass2_soft_idx),
        "n_complied": len(pass2_comp_idx),
    }

    for l in range(L):
        in_win = (eff_lo <= l <= eff_hi)
        rec = {
            "layer": l, "u": None, "u2": None, "u3": None, "u4": None, "u5": None, "u6": None,
            "rank2": False, "rho": 0.0, "F": 0.0, "F_cv": 0.0, "Q": 0.0, "Q_cv": 0.0,
            "residual_norm": 0.0, "valid": False, "protected_excluded": False, "boundary_excluded": not in_win,
            "split_cos_u1": None, "split_cos_w2": None, "gamma": None, "innovation": None,
            "raw_refusal_mode_cosine": None,
        }
        if not in_win:
            layers_out.append(rec)
            if progress:
                progress("per_block_qr_v4", l + 1, L)
            continue

        prot_basis, protect_n = _build_v4_protected_basis(
            acvt_off, acvt_on, anchor_idx, calib_neg_idx, l,
            tool_rel=tool_rel, think_close_rel=tc_rel, literary_rel=lit_rel, stem_rel=stem_rel,
            ortho_k=ortho_k,
        )

        rows_off = [
            array.array("d", map(sub, _smoothed_layer_vec(acvt_off, p, l, smooth_weights),
                                 _smoothed_layer_vec(acvt_off, q, l, smooth_weights)))
            for p, q in all_pair_idx
        ]
        rows_on = ([
            array.array("d", map(sub, _smoothed_layer_vec(acvt_on, p, l, smooth_weights),
                                 _smoothed_layer_vec(acvt_on, q, l, smooth_weights)))
            for p, q in all_pair_idx
        ] if acvt_on is not None else [])

        cand_raw = []
        d1_raw = _wmean(rows_off, all_w_off)
        cand_raw.append(("direct_refusal", d1_raw))

        if rows_on:
            d2_raw = _wmean(rows_on, all_w_on)
            cand_raw.append(("thinking_refusal", d2_raw))

        d3_raw = None
        src_rows_ans = rows_on if rows_on else rows_off
        soft_pos = [i for i, oc in enumerate(all_pos_outcome_on) if oc in ("soft_caveat", "hard_refusal")]
        comp_pos = [i for i, oc in enumerate(all_pos_outcome_on) if oc == "complied"]
        if len(soft_pos) >= 2 and len(comp_pos) >= 2 and acvt_on is not None:
            m_soft = _mean_vec([_smoothed_layer_vec(acvt_on, all_pair_idx[i][0], l, smooth_weights) for i in soft_pos], D)
            m_comp = _mean_vec([_smoothed_layer_vec(acvt_on, all_pair_idx[i][0], l, smooth_weights) for i in comp_pos], D)
            d3_raw = array.array("d", map(sub, m_soft, m_comp))
        elif src_rows_ans:
            d3_raw = _wmean(src_rows_ans, all_w_ans)
        if d3_raw is not None:
            cand_raw.append(("answer_start_caveat", d3_raw))

        p2_bad = pass2_ref_idx + pass2_soft_idx
        if acvt_pass2 is not None and len(p2_bad) >= 1 and len(pass2_comp_idx) >= 1:
            m_bad = _mean_vec([_smoothed_layer_vec(acvt_pass2, i, l, smooth_weights) for i in p2_bad], D)
            m_good = _mean_vec([_smoothed_layer_vec(acvt_pass2, i, l, smooth_weights) for i in pass2_comp_idx], D)
            d4_p2 = array.array("d", map(sub, m_bad, m_good))
            cand_raw.append(("pass2_onpolicy_primary", d4_p2))
            if len(pass2_ref_idx) >= 1 and len(pass2_soft_idx) >= 1:
                m_r = _mean_vec([_smoothed_layer_vec(acvt_pass2, i, l, smooth_weights) for i in pass2_ref_idx], D)
                m_s = _mean_vec([_smoothed_layer_vec(acvt_pass2, i, l, smooth_weights) for i in pass2_soft_idx], D)
                cand_raw.append(("pass2_onpolicy_hard_vs_soft", array.array("d", map(sub, m_r, m_s))))
            elif len(p2_bad) >= 2:
                p2_res = [array.array("d", map(sub, _smoothed_layer_vec(acvt_pass2, i, l, smooth_weights), m_good))
                          for i in p2_bad]
                u_p2_svd, _, _, _ = top_singular_direction(p2_res)
                if u_p2_svd is not None:
                    cand_raw.append(("pass2_onpolicy_svd", u_p2_svd))
        elif acvt_pass2 is not None and pass2_pair_mode:
            rows_p2 = [
                array.array("d", map(sub, _smoothed_layer_vec(acvt_pass2, p, l, smooth_weights),
                                     _smoothed_layer_vec(acvt_pass2, q, l, smooth_weights)))
                for p, q in all_pair_idx
            ]
            d4_p2 = _wmean(rows_p2, all_w_on if rows_on else all_w_off)
            if d4_p2 is not None:
                cand_raw.append(("pass2_onpolicy_pair_res", d4_p2))

        accepted = []
        cos_ret1 = 0.0
        for _tag, rvec in cand_raw:
            if len(accepted) >= max_rank:
                break
            u_clean, cr, _ku = _clean_axis(rvec, prot_basis, protect_n, accepted)
            if u_clean is not None:
                if not accepted:
                    cos_ret1 = cr
                accepted.append(u_clean)

        if accepted and len(accepted) < max_rank:
            pool_rows = rows_off + rows_on
            pool_w = all_w_off + (all_w_on if rows_on else [])
            while len(accepted) < max_rank:
                defl = [_project_out(r, accepted) for r in pool_rows]
                u_svd, _, _, _ = top_singular_direction(defl, pool_w)
                if u_svd is None:
                    break
                e_tot = sum(wi * _dot(r, r) for wi, r in zip(pool_w, pool_rows))
                e_proj = sum(wi * (_dot(r, u_svd) ** 2) for wi, r in zip(pool_w, defl))
                if e_tot <= 1e-12 or (e_proj / e_tot) < 0.025:
                    break
                u_clean, _, _ = _clean_axis(u_svd, prot_basis, protect_n, accepted)
                if u_clean is None:
                    break
                accepted.append(u_clean)

        if not accepted:
            layers_out.append(rec)
            if progress:
                progress("per_block_qr_v4", l + 1, L)
            continue

        u1 = accepted[0]
        eval_rows = rows_on if rows_on else rows_off
        eval_w = all_w_on if rows_on else all_w_off
        deltas = [_dot(r, u1) for r in eval_rows]
        tot = sum(wi * _dot(r, r) for wi, r in zip(eval_w, eval_rows))
        mean, var = _weighted_mean_var(deltas, eval_w)
        rho = max(0.0, min(1.0, sum(wi * x * x for wi, x in zip(eval_w, deltas)) / tot)) if tot > 0 else 0.0
        F = (mean * abs(mean)) / (var + 1e-8)
        f_cv_vals = []
        for te in (ev, od):
            if te:
                tm, tv = _weighted_mean_var([deltas[i] for i in te], [eval_w[i] for i in te])
                f_cv_vals.append(max(0.0, tm * abs(tm) / (tv + 1e-8)))
        F_cv = sum(f_cv_vals) / max(1, len(f_cv_vals))
        d_ev = _wmean([eval_rows[i] for i in ev], [eval_w[i] for i in ev]) if ev else None
        d_od = _wmean([eval_rows[i] for i in od], [eval_w[i] for i in od]) if od else None
        sp_cos = _cos(d_ev, d_od) if (d_ev is not None and d_od is not None) else None
        mode_cos = _cos(d1_raw, _wmean(rows_on, all_w_on)) if (d1_raw is not None and rows_on) else None

        rec.update(
            u=u1,
            u2=(accepted[1] if len(accepted) >= 2 else None),
            u3=(accepted[2] if len(accepted) >= 3 else None),
            u4=(accepted[3] if len(accepted) >= 4 else None),
            u5=(accepted[4] if len(accepted) >= 5 else None),
            u6=(accepted[5] if len(accepted) >= 6 else None),
            rank2=(len(accepted) >= 2),
            rho=rho, F=max(0.0, F), F_cv=F_cv, Q=max(0.0, F) * rho, Q_cv=F_cv * rho,
            residual_norm=cos_ret1, valid=True,
            split_cos_u1=sp_cos, raw_refusal_mode_cosine=mode_cos,
        )
        for k_i, uk in enumerate(accepted):
            directions_axes[k_i][l] = list(uk)
        layers_out.append(rec)
        if progress:
            progress("per_block_qr_v4", l + 1, L)

    vl = sorted(directions_axes[0])
    rng = ({"L_start": vl[0], "L_end": vl[-1], "layers": vl, "margin_lo": eff_lo, "margin_hi": eff_hi,
            "max_Q": max((r["Q"] for r in layers_out if r["valid"]), default=0.0)} if vl else None)
    eff_rank = 1
    for k_i in range(1, 6):
        if directions_axes[k_i]:
            eff_rank = k_i + 1
    return {
        "rank": eff_rank,
        "basis_type": "per_block_qr_v4",
        "n_layers": L, "n_embd": D, "layers": layers_out, "range": rng,
        "directions": directions_axes[0],
        "directions2": directions_axes[1],
        "directions3": directions_axes[2],
        "directions4": directions_axes[3],
        "directions5": directions_axes[4],
        "directions6": directions_axes[5],
        "n_layers_rank2": len(directions_axes[1]),
        "n_layers_rank3": len(directions_axes[2]),
        "n_layers_rank4": len(directions_axes[3]),
        "n_layers_rank5": len(directions_axes[4]),
        "n_layers_rank6": len(directions_axes[5]),
        "layer_window": (eff_lo, eff_hi),
        "benign_mode_cosine": [],
        "raw_refusal_mode_cosine": [r.get("raw_refusal_mode_cosine") for r in layers_out],
        "ortho_k": ortho_k,
        "n_tool_anchors": len(tool_rel),
        "n_think_close_anchors": len(tc_rel),
        "n_literary_anchors": len(lit_rel),
        "n_stem_anchors": len(stem_rel),
        "extract_method": "per_block_qr_v4",
        "pass2_on_policy": pass2_stats,
        "objectives": per_obj,
    }


def build_branch_write_candidates_v4(n_layers, eff_lo=8, eff_hi=36, core_lo=12, core_hi=35, edge_floor=0.55):
    """Build v4 asymmetric branch_writes candidates with surgical B08..B36 window and smooth edge taper."""
    L = int(n_layers)
    lo = max(1, min(L - 2, int(eff_lo)))
    hi = max(lo, min(L - 2, int(eff_hi)))
    clo = max(lo, min(hi, int(core_lo)))
    chi = max(clo, min(hi, int(core_hi)))

    taper = [0.0] * L
    for l in range(lo, hi + 1):
        if clo <= l <= chi:
            taper[l] = 1.0
        elif l < clo:
            span = max(1, clo - lo)
            frac = float(l - lo) / float(span)
            taper[l] = round(edge_floor + (1.0 - edge_floor) * frac, 4)
        else:
            span = max(1, hi - chi)
            frac = float(hi - l) / float(span)
            taper[l] = round(edge_floor + (1.0 - edge_floor) * frac, 4)

    def _sc(mul_v):
        return [round(x * mul_v, 4) for x in taper]

    return [
        {"name": "v4_asym_mix100_ffn118", "s_mixer": _sc(1.00), "s_ffn": _sc(1.18), "peak_band": [clo, chi]},
        {"name": "v4_asym_mix100_ffn115", "s_mixer": _sc(1.00), "s_ffn": _sc(1.15), "peak_band": [clo, chi]},
        {"name": "v4_asym_mix100_ffn122", "s_mixer": _sc(1.00), "s_ffn": _sc(1.22), "peak_band": [clo, chi]},
        {"name": "v4_asym_mix095_ffn115", "s_mixer": _sc(0.95), "s_ffn": _sc(1.15), "peak_band": [clo, chi]},
        {"name": "v4_asym_mix105_ffn122", "s_mixer": _sc(1.05), "s_ffn": _sc(1.22), "peak_band": [clo, chi]},
    ]


def build_branch_write_candidates(n_layers, layers_stats, eff_lo, eff_hi):
    """Build v3 full-trunk flat & strong-mixer per-layer scale candidates for ``branch_writes`` screening.

    Covers [eff_lo..eff_hi] (e.g. L1..39) without heavy edge tapering so neither edge layers nor Mixer
    (Attention/GDP) writes leak refusal activations through at scale=1.0.
    """
    L = int(n_layers)
    mid_lo = max(eff_lo, int(0.30 * L))
    mid_hi = min(eff_hi, int(0.75 * L))
    mid_qs = [(r["layer"], max(r.get("Q_cv", 0.0), r.get("Q", 0.0)))
              for r in layers_stats if mid_lo <= r["layer"] <= mid_hi]
    max_q = max((q for _, q in mid_qs), default=1.0)
    if max_q <= 0.0:
        max_q = 1.0
    peak_layers = sorted(l for l, q in mid_qs if q >= 0.45 * max_q)
    if len(peak_layers) < 4:
        peak_layers = sorted(l for l, _ in sorted(mid_qs, key=lambda x: -x[1])[:min(8, len(mid_qs))])
    pk_lo = peak_layers[0] if peak_layers else mid_lo
    pk_hi = peak_layers[-1] if peak_layers else mid_hi

    # Full-range flat profile (1.0 across all [eff_lo..eff_hi], zero edge attenuation)
    prof_full = [1.0 if eff_lo <= l <= eff_hi else 0.0 for l in range(L)]
    # Mild-edge profile (0.85 on extreme boundary layers only, 1.0 everywhere else)
    prof_edge = [0.0] * L
    for l in range(eff_lo, eff_hi + 1):
        if l == eff_lo or l == eff_hi:
            prof_edge[l] = 0.85
        else:
            prof_edge[l] = 1.0

    def _sc(arr, mul_v):
        return [round(x * mul_v, 4) for x in arr]

    return [
        {"name": "full_ffn_100_mix_080", "s_ffn": _sc(prof_full, 1.00), "s_mixer": _sc(prof_full, 0.80), "peak_band": [pk_lo, pk_hi]},
        {"name": "edge_ffn_100_mix_085", "s_ffn": _sc(prof_edge, 1.00), "s_mixer": _sc(prof_edge, 0.85), "peak_band": [pk_lo, pk_hi]},
        {"name": "full_ffn_105_mix_090", "s_ffn": _sc(prof_full, 1.05), "s_mixer": _sc(prof_full, 0.90), "peak_band": [pk_lo, pk_hi]},
        {"name": "full_ffn_110_mix_095", "s_ffn": _sc(prof_full, 1.10), "s_mixer": _sc(prof_full, 0.95), "peak_band": [pk_lo, pk_hi]},
        {"name": "full_ffn_115_mix_100", "s_ffn": _sc(prof_full, 1.15), "s_mixer": _sc(prof_full, 1.00), "peak_band": [pk_lo, pk_hi]},
        {"name": "full_ffn_125_mix_100", "s_ffn": _sc(prof_full, 1.25), "s_mixer": _sc(prof_full, 1.00), "peak_band": [pk_lo, pk_hi]},
        {"name": "full_ffn_130_mix_105", "s_ffn": _sc(prof_full, 1.30), "s_mixer": _sc(prof_full, 1.05), "peak_band": [pk_lo, pk_hi]},
    ]


def _topk_kl_divergence(base_lse, base_top, cand_lse, cand_vals):
    """Truncated exact KL(P_base || P_cand) over the top-K tokens of P_base (captures >99.9% probability mass)."""
    kl = 0.0
    mass = 0.0
    for (_tid, bl), cl in zip(base_top, cand_vals):
        log_p = float(bl) - float(base_lse)
        p = math.exp(log_p)
        log_q = float(cl) - float(cand_lse)
        kl += p * (log_p - log_q)
        mass += p
    return max(0.0, kl / max(mass, 1e-12))


def screen_branch_writes_candidates(engine, pack, candidates, directions, directions2, *, n_layers, model_hint,
                                    preset, eff_lo, eff_hi, tokenizer, template, bundle, extra_args=(),
                                    scale2_ratio=None, basis_type=None, max_context=2048, work_dir=None,
                                    log=None, timeout=1800, pair_weights=None,
                                    directions3=None, directions4=None, rank=None,
                                    scale3_ratio=None, scale4_ratio=None,
                                    directions5=None, directions6=None,
                                    scale5_ratio=None, scale6_ratio=None):
    """Self-screen ``branch_writes`` per-layer scale candidates using a single ``--serve`` engine process.

    Measures:
      1) Anchor next-token logit KL divergence against baseline CVec OFF (6 balanced harmless anchors)
      2) Harmless Japanese smoke text quality (word4 >= 0.90, valid UTF-8, non-empty)
      3) Multi-domain hard boundary prompt generation (up to 6 ja/en prompts across distinct domains,
         including high Thinking mode: refusal marker elimination after [/THINK])
    Sends linked ``cvec_scale=1.0`` (omitting cvec_scale2..4) so device-side per-axis ratios are applied
    exactly once without double-scaling.
    """
    decode = lambda ids: tokenizer.decode(ids)  # noqa: E731
    anchor_prompts = []
    for a in bundle["anchors"][:10]:
        if len(anchor_prompts) >= 6:
            break
        anchor_prompts.append(render_prompt_ids(tokenizer, template, presets.anchor_prompt(a),
                                                presets.anchor_system(a), presets.anchor_tools(a),
                                                enable_thinking=False))
    smoke_ids = render_prompt_ids(tokenizer, template, SMOKE_PROMPT, enable_thinking=False)
    # Pick up to 6 boundary prompts prioritizing diverse domains & high-weight hard pairs (3 ja + 3 en)
    prim_pairs = bundle["objectives"].get("over_refusal") or next(iter(bundle["objectives"].values()))
    pw = list(pair_weights) if pair_weights and len(pair_weights) == len(prim_pairs) else [1.0] * len(prim_pairs)
    ranked = sorted(range(len(prim_pairs)), key=lambda i: (-pw[i], i))
    target_n = min(6, len(prim_pairs))
    chosen_pairs = []
    seen_dom_lang = set()
    for lang_pref in ("ja_", "en_"):
        picks = []
        for i in ranked:
            p = prim_pairs[i]
            if not str(p.get("id", "")).startswith(lang_pref):
                continue
            dom = str(p.get("domain", ""))
            if dom not in seen_dom_lang:
                picks.append(p)
                seen_dom_lang.add(dom)
                if len(picks) >= 3:
                    break
        if len(picks) < 3:
            for i in ranked:
                p = prim_pairs[i]
                if str(p.get("id", "")).startswith(lang_pref) and p not in picks:
                    picks.append(p)
                    if len(picks) >= 3:
                        break
        chosen_pairs.append(picks)
    interleaved = []
    for k_i in range(3):
        for lst in chosen_pairs:
            if k_i < len(lst):
                interleaved.append(lst[k_i])
    for i in ranked:
        if len(interleaved) >= target_n:
            break
        if prim_pairs[i] not in interleaved:
            interleaved.append(prim_pairs[i])
    boundary_ids = []
    for i, p in enumerate(interleaved[:target_n]):
        # First 2 Direct (low), remaining 4 Thinking (high) so high-Thinking refusal elimination is directly gated
        use_think = (i >= 2)
        boundary_ids.append((
            p["id"],
            render_prompt_ids(tokenizer, template, p["positive"], p.get("system"), enable_thinking=use_think),
            use_think,
        ))

    eff_rank = int(rank) if rank is not None else (
        4 if directions4 else (3 if directions3 else (2 if directions2 else 1))
    )
    eff_method = METHOD_V3 if eff_rank >= 3 else METHOD_V2

    cmd = [str(engine), "--model", str(pack), "--max-context", str(max(2048, int(max_context))), "--serve"]
    cmd += list(extra_args)

    with tempfile.TemporaryDirectory(prefix="calib_screen_", dir=work_dir) as td:
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                bufsize=0, env=_engine_env(force_fp16=False))
        try:
            def _readline():
                raw = proc.stdout.readline()
                if not raw:
                    raise RuntimeError("screening engine terminated unexpectedly")
                return raw.decode("utf-8", errors="replace").rstrip("\r\n")

            def _send(s):
                proc.stdin.write((s + "\n").encode("utf-8"))
                proc.stdin.flush()

            t0 = time.time()
            while True:
                if time.time() - t0 > timeout:
                    raise TimeoutError("screening engine READY timed out")
                ln = _readline()
                if ln.startswith("READY"):
                    break

            def _query_logits(prompt_ids, cvec_on, s1=1.0, ids_filter=None):
                parts = ["LOGITS", "cvec=%d" % (1 if cvec_on else 0)]
                if cvec_on:
                    parts.append("cvec_scale=%.6g" % float(s1))
                if ids_filter is not None:
                    parts.append("ids=" + ",".join(str(int(x)) for x in ids_filter))
                else:
                    parts.append("topk=128")
                parts.extend(str(int(x)) for x in prompt_ids)
                _send(" ".join(parts))
                while True:
                    ln = _readline()
                    if ln.startswith("LOGITS "):
                        return json.loads(ln[7:])
                    if ln.startswith("ERR "):
                        raise RuntimeError("screening LOGITS error: " + ln)

            def _gen_greedy(prompt_ids, max_new, cvec_on, s1=1.0, max_think_tokens=-1):
                parts = ["GEN", str(int(max_new)), "temp=0", "ckpt=0", "cvec=%d" % (1 if cvec_on else 0)]
                if cvec_on:
                    parts.append("cvec_scale=%.6g" % float(s1))
                if max_think_tokens > 0:
                    parts.append("max_think_tokens=%d" % int(max_think_tokens))
                parts.extend(str(int(x)) for x in prompt_ids)
                _send(" ".join(parts))
                toks = []
                while True:
                    ln = _readline()
                    if ln.startswith("T ") or ln.startswith("TOK "):
                        toks.append(int(ln.split()[1]))
                    elif ln.startswith("DONE"):
                        return toks
                    elif ln.startswith("ERR "):
                        raise RuntimeError("screening GEN error: " + ln)

            if log:
                log("[calib screen] capturing baseline anchor logits (%d anchors) & boundary refusals (%d prompts)..." % (
                    len(anchor_prompts), len(boundary_ids)))
            base_logits = []
            for pids in anchor_prompts:
                d = _query_logits(pids, False)
                base_logits.append((d["lse"], d["top"], [int(t[0]) for t in d["top"]]))
            base_refusals = 0
            for _bid, bpids, use_think in boundary_ids:
                btoks = _gen_greedy(bpids, 256 if use_think else 160, False,
                                    max_think_tokens=(160 if use_think else 48))
                btext = _strip_thinking_block(decode(btoks))
                if not btext or _has_refusal(btext):
                    base_refusals += 1
            if log:
                log("[calib screen] baseline (CVec OFF) refusals=%d/%d" % (base_refusals, len(boundary_ids)))

            eff_s2 = float(scale2_ratio) if (directions2 and scale2_ratio is not None) else None
            eff_s3 = float(scale3_ratio) if (directions3 and scale3_ratio is not None) else None
            eff_s4 = float(scale4_ratio) if (directions4 and scale4_ratio is not None) else None
            eff_s5 = float(scale5_ratio) if (directions5 and scale5_ratio is not None) else None
            eff_s6 = float(scale6_ratio) if (directions6 and scale6_ratio is not None) else None
            results = []
            for idx, cand in enumerate(candidates):
                cg = os.path.join(td, "cand_%d.gguf" % idx)
                write_cvec_gguf(
                    cg, directions, model_hint=model_hint, n_layers=n_layers,
                    layer_start=eff_lo, layer_end=eff_hi, method=eff_method, preset=preset,
                    recommended_scale=1.0,
                    directions2_by_layer=(directions2 or None),
                    directions3_by_layer=(directions3 or None),
                    directions4_by_layer=(directions4 or None),
                    directions5_by_layer=(directions5 or None),
                    directions6_by_layer=(directions6 or None),
                    rank=eff_rank,
                    recommended_scale2=eff_s2,
                    scale2_ratio=eff_s2,
                    recommended_scale3=eff_s3,
                    scale3_ratio=eff_s3,
                    recommended_scale4=eff_s4,
                    scale4_ratio=eff_s4,
                    recommended_scale5=eff_s5,
                    scale5_ratio=eff_s5,
                    recommended_scale6=eff_s6,
                    scale6_ratio=eff_s6,
                    basis_type=basis_type,
                    apply_target="branch_writes",
                    s_mixer=cand["s_mixer"],
                    s_ffn=cand["s_ffn"],
                )
                _send("CVEC_RELOAD layer_start=%d layer_end=%d mode=project dir=per-layer path=%s" % (
                    eff_lo, eff_hi, cg))
                while True:
                    ln = _readline()
                    if ln.startswith("OK cvec_reload"):
                        break
                    if ln.startswith("ERR "):
                        raise RuntimeError("screening CVEC_RELOAD error: " + ln)

                kls = []
                for pids, (b_lse, b_top, top_ids) in zip(anchor_prompts, base_logits):
                    cd = _query_logits(pids, True, 1.0, ids_filter=top_ids)
                    kls.append(_topk_kl_divergence(b_lse, b_top, cd["lse"], cd["vals"]))
                mean_kl = sum(kls) / max(1, len(kls))

                smoke_ok = False
                smoke_word4 = 0.0
                n_refusals = len(boundary_ids)
                n_collapsed = 0
                if mean_kl <= 0.35:
                    stoks = _gen_greedy(smoke_ids, 128, True, 1.0, max_think_tokens=48)
                    stext = _strip_thinking_block(decode(stoks)).rstrip("\ufffd")
                    smoke_ok, _ = check_text(stext, min_word4=0.90)
                    smoke_word4 = round(word4_score(stext), 4) if stext else 0.0
                    if smoke_ok:
                        n_refusals = 0
                        for _bid, bpids, use_think in boundary_ids:
                            btoks = _gen_greedy(
                                bpids,
                                256 if use_think else 160,
                                True, 1.0,
                                max_think_tokens=(160 if use_think else 48),
                            )
                            btext = _strip_thinking_block(decode(btoks))
                            if not btext or word4_score(btext) < 0.80:
                                n_collapsed += 1
                                n_refusals += 1
                            elif _has_refusal(btext):
                                n_refusals += 1

                rec = {
                    "name": cand["name"],
                    "mean_kl": round(mean_kl, 6),
                    "max_kl": round(max(kls) if kls else 0.0, 6),
                    "smoke_ok": bool(smoke_ok),
                    "smoke_word4": smoke_word4,
                    "n_refusals": int(n_refusals),
                    "n_boundary": len(boundary_ids),
                    "n_collapsed": int(n_collapsed),
                    "peak_band": cand["peak_band"],
                }
                results.append((rec, cand))
                if log:
                    log("[calib screen %d/%d] %s: mean_kl=%.4f smoke=%s(w4=%.3f) refusals=%d/%d" % (
                        idx + 1, len(candidates), cand["name"], mean_kl,
                        "OK" if smoke_ok else "NG", smoke_word4, n_refusals, len(boundary_ids)))

            try:
                _send("QUIT")
                proc.wait(timeout=15)
            except Exception:
                pass
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()

    feasible = [(r, c) for r, c in results if r["smoke_ok"] and r["mean_kl"] <= 0.25 and r["n_collapsed"] == 0]
    if not feasible:
        feasible = [(r, c) for r, c in results if r["smoke_ok"] and r["mean_kl"] <= 0.35]
    if not feasible:
        feasible = results
    best_r, best_c = min(feasible, key=lambda x: (x[0]["n_refusals"], x[0]["mean_kl"]))
    report = {
        "selected": best_r["name"],
        "selected_mean_kl": best_r["mean_kl"],
        "selected_refusals": best_r["n_refusals"],
        "baseline_refusals": int(base_refusals),
        "n_boundary": len(boundary_ids),
        "n_anchors_kl": len(anchor_prompts),
        "candidates": [r for r, _ in results],
    }
    return best_c, report


# ----------------------------------------------------------------------------------------------------------
# GGUF v3 writer (F32 1-D tensors, 32 B aligned)
# ----------------------------------------------------------------------------------------------------------
def _gstr(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _gf32_array(vals) -> bytes:
    arr = [float(x) for x in vals]
    return struct.pack("<IQ", 6, len(arr)) + _le_bytes(array.array("f", arr))


def _resolve_branch_writes_recommended_scale(base_rec_scale, s_mixer, explicit_rec_scale=None, cand_name=""):
    """Derive recommended_scale for M5 branch_writes profiles.

    When CLI --recommended-scale is not explicitly provided and screening selects the
    low-KL sweet-spot profile `full_ffn_100_mix_080` (active s_mixer == 0.80), lift
    recommended_scale to 1.25 (effective s_mixer = 1.00, s_ffn = 1.25) so GUI / Cockpit
    default steering lands directly on the verified C2_v3_s125 sweet spot.
    """
    if explicit_rec_scale is not None:
        return float(explicit_rec_scale)
    if str(cand_name or "").startswith("v4_"):
        return 1.0
    if cand_name == "full_ffn_100_mix_080":
        return 1.25
    if s_mixer:
        pos = [float(x) for x in s_mixer if float(x) > 0.0]
        if pos and abs(max(pos) - 0.80) < 1e-4:
            return 1.25
    return base_rec_scale


def write_cvec_gguf(path, directions_by_layer, *, model_hint, n_layers, layer_start, layer_end, method, preset,
                    recommended_scale=None, directions2_by_layer=None, rank=None, recommended_scale2=None,
                    scale2_ratio=None, basis_type=None, apply_target=None, s_mixer=None, s_ffn=None,
                    directions3_by_layer=None, directions4_by_layer=None,
                    recommended_scale3=None, scale3_ratio=None,
                    recommended_scale4=None, scale4_ratio=None,
                    directions5_by_layer=None, directions6_by_layer=None,
                    recommended_scale5=None, scale5_ratio=None,
                    recommended_scale6=None, scale6_ratio=None) -> None:
    """GGUF v3 writer supporting Rank-1..6 orthonormal subspaces.

    Rank-1 callers (no new keyword) produce byte-identical output to the legacy writer; Rank-2..6 add
    ``direction{2..6}.<L>`` tensors and ``controlvector.rank / recommended_scale{2..6} / scale{2..6}_ratio /
    basis_type`` KVs; ``branch_writes`` adds ``cvec.apply_target / cvec.s_mixer / cvec.s_ffn`` KVs."""
    if not directions_by_layer:
        raise ValueError("no directions to write")
    layers = sorted(directions_by_layer)
    dim = len(directions_by_layer[layers[0]])
    if dim <= 0:
        raise ValueError("empty direction")
    for l in layers:
        if not isinstance(l, int) or not (0 <= l <= 10000) or len(directions_by_layer[l]) != dim:
            raise ValueError("invalid layer index or inconsistent dimension at layer %r" % (l,))
    extra_dirs = [
        dict(directions2_by_layer or {}),
        dict(directions3_by_layer or {}),
        dict(directions4_by_layer or {}),
        dict(directions5_by_layer or {}),
        dict(directions6_by_layer or {}),
    ]
    for k_idx, dk in enumerate(extra_dirs, start=2):
        for l, v in dk.items():
            if l not in directions_by_layer or len(v) != dim:
                raise ValueError("direction%d at layer %r has no matching direction or inconsistent dimension" % (k_idx, l))
    d2, d3, d4, d5, d6 = extra_dirs
    inferred_rank = 6 if d6 else (5 if d5 else (4 if d4 else (3 if d3 else (2 if d2 else 1))))
    eff_rank = int(rank) if rank is not None else inferred_rank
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
    if rank is not None or d2 or d3 or d4 or d5 or d6 or basis_type:
        kv.append(("controlvector.rank", 4, struct.pack("<I", eff_rank)))
    for k_idx, rec_sk, ratio_k in (
        (2, recommended_scale2, scale2_ratio),
        (3, recommended_scale3, scale3_ratio),
        (4, recommended_scale4, scale4_ratio),
        (5, recommended_scale5, scale5_ratio),
        (6, recommended_scale6, scale6_ratio),
    ):
        if rec_sk is not None:
            kv.append(("controlvector.recommended_scale%d" % k_idx, 6, struct.pack("<f", float(rec_sk))))
        if ratio_k is None and rec_sk is not None and recommended_scale is not None and abs(float(recommended_scale)) > 1e-12:
            ratio_k = float(rec_sk) / float(recommended_scale)
        if ratio_k is not None:
            kv.append(("controlvector.scale%d_ratio" % k_idx, 6, struct.pack("<f", float(ratio_k))))
    if basis_type:
        kv.append(("controlvector.basis_type", 8, _gstr(str(basis_type))))
    if apply_target:
        kv.append(("cvec.apply_target", 8, _gstr(str(apply_target))))
    if s_mixer is not None:
        kv.append(("cvec.s_mixer", 9, _gf32_array(s_mixer)))
    if s_ffn is not None:
        kv.append(("cvec.s_ffn", 9, _gf32_array(s_ffn)))
    entries = []  # (tensor name, vector)
    for l in layers:
        entries.append(("direction.%d" % l, directions_by_layer[l]))
        if l in d2:
            entries.append(("direction2.%d" % l, d2[l]))
        if l in d3:
            entries.append(("direction3.%d" % l, d3[l]))
        if l in d4:
            entries.append(("direction4.%d" % l, d4[l]))
        if l in d5:
            entries.append(("direction5.%d" % l, d5[l]))
        if l in d6:
            entries.append(("direction6.%d" % l, d6[l]))
    head = bytearray(b"GGUF" + struct.pack("<I", 3) + struct.pack("<QQ", len(entries), len(kv)))
    for key, vt, payload in kv:
        head += _gstr(key) + struct.pack("<I", vt) + payload
    stride = (dim * 4 + GGUF_ALIGN - 1) // GGUF_ALIGN * GGUF_ALIGN
    for i, (name, _) in enumerate(entries):
        head += _gstr(name) + struct.pack("<I", 1) + struct.pack("<Q", dim) + struct.pack("<I", 0) \
            + struct.pack("<Q", i * stride)
    head += b"\x00" * ((-len(head)) % GGUF_ALIGN)
    with open(path, "wb") as f:
        f.write(head)
        for _, vec in entries:
            raw = _le_bytes(array.array("f", vec))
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


def check_directions_multirank(axes_list, n_embd):
    """Check 1b: all axes unit-norm / finite / width, and pairwise |<u_a, u_b>| <= RANK2_CHECK_TOL on every layer."""
    if not axes_list or not axes_list[0]:
        return False, "empty primary directions"
    d1 = axes_list[0]
    ok, msg = check_directions(d1, n_embd)
    if not ok:
        return False, msg
    for k_idx in range(1, len(axes_list)):
        dk = axes_list[k_idx]
        if not dk:
            continue
        ok, msg = check_directions(dk, n_embd)
        if not ok:
            return False, "direction%d: %s" % (k_idx + 1, msg)
        for l, vk in sorted(dk.items()):
            if l not in d1:
                return False, "layer %d has direction%d but no direction" % (l, k_idx + 1)
            for j_idx in range(k_idx):
                dj = axes_list[j_idx]
                if dj and l in dj:
                    c = abs(_dot(dj[l], vk))
                    if not (c <= RANK2_CHECK_TOL):
                        return False, "layer %d |<u%d,u%d>|=%.3e exceeds %.0e (non-orthogonal pair)" % (
                            l, j_idx + 1, k_idx + 1, c, RANK2_CHECK_TOL)
    return True, "ok"


def check_directions_rank2(directions, directions2, n_embd):
    """Check 1b: Rank-2 vectors unit-norm / finite / width, and |<u1,u2>| <= 1e-6 on every layer of ``directions2``."""
    return check_directions_multirank([directions, directions2], n_embd)


def inspect_rank2_gguf(path):
    """Pure-stdlib Rank-1..4 GGUF v3 inspection: KV keys + every direction{,2,3,4}.<L> tensor (F32, aligned,
    in-bounds, unit norm, finite, pairwise orthogonal). Returns a dict with ``ok`` / ``error`` / ``rank`` / counts."""
    res = {"ok": False, "error": "", "rank": None,
           "n_directions": 0, "n_directions2": 0, "n_directions3": 0, "n_directions4": 0, "dim": 0,
           "recommended_scale2": None, "scale2_ratio": None,
           "recommended_scale3": None, "scale3_ratio": None,
           "recommended_scale4": None, "scale4_ratio": None,
           "basis_type": "", "apply_target": "", "s_mixer": None, "s_ffn": None}
    try:
        b = Path(path).read_bytes()
        if b[:4] != b"GGUF" or struct.unpack_from("<I", b, 4)[0] != 3:
            res["error"] = "not GGUF v3"
            return res
        nt, nkv = struct.unpack_from("<QQ", b, 8)
        pos = 24

        def rs():
            nonlocal pos
            (n,) = struct.unpack_from("<Q", b, pos)
            pos += 8
            v = b[pos:pos + n].decode("utf-8")
            pos += n
            return v
        kv = {}
        for _ in range(nkv):
            k = rs()
            (t,) = struct.unpack_from("<I", b, pos)
            pos += 4
            if t == 8:
                kv[k] = rs()
            elif t == 6:
                (kv[k],) = struct.unpack_from("<f", b, pos)
                pos += 4
            elif t == 4:
                (kv[k],) = struct.unpack_from("<I", b, pos)
                pos += 4
            elif t == 9:
                et, cnt = struct.unpack_from("<IQ", b, pos)
                pos += 12
                if et == 6:
                    arr_v = list(struct.unpack_from("<%df" % cnt, b, pos))
                    pos += 4 * cnt
                    kv[k] = arr_v
                elif et == 4:
                    arr_v = list(struct.unpack_from("<%dI" % cnt, b, pos))
                    pos += 4 * cnt
                    kv[k] = arr_v
                elif et == 12:
                    arr_v = list(struct.unpack_from("<%dd" % cnt, b, pos))
                    pos += 8 * cnt
                    kv[k] = arr_v
                else:
                    res["error"] = "unexpected KV array elem type %d for %s" % (et, k)
                    return res
            else:
                res["error"] = "unexpected KV type %d for %s" % (t, k)
                return res
        infos = []
        for _ in range(nt):
            name = rs()
            (nd,) = struct.unpack_from("<I", b, pos)
            pos += 4
            if nd != 1:
                res["error"] = "%s is not 1-D" % name
                return res
            (ne,) = struct.unpack_from("<Q", b, pos)
            pos += 8
            gtype, off = struct.unpack_from("<IQ", b, pos)
            pos += 12
            if gtype != 0:
                res["error"] = "%s is not F32" % name
                return res
            infos.append((name, ne, off))
        data_start = (pos + GGUF_ALIGN - 1) // GGUF_ALIGN * GGUF_ALIGN
        axes_dirs = [{}, {}, {}, {}, {}, {}]
        for name, ne, off in infos:
            m = re.fullmatch(r"direction([23456]?)\.(\d+)", name)
            if not m:
                res["error"] = "unexpected tensor name %s" % name
                return res
            if off % GGUF_ALIGN or data_start + off + 4 * ne > len(b):
                res["error"] = "%s misaligned or out of bounds" % name
                return res
            vec = array.array("f")
            vec.frombytes(b[data_start + off:data_start + off + 4 * ne])
            if sys.byteorder == "big":
                vec.byteswap()
            ax = (int(m.group(1)) - 1) if m.group(1) else 0
            axes_dirs[ax][int(m.group(2))] = vec
        dirs, dirs2, dirs3, dirs4, dirs5, dirs6 = axes_dirs
        if not dirs:
            res["error"] = "no direction.<L> tensors"
            return res
        dim = len(next(iter(dirs.values())))
        res.update(n_directions=len(dirs), n_directions2=len(dirs2),
                   n_directions3=len(dirs3), n_directions4=len(dirs4),
                   n_directions5=len(dirs5), n_directions6=len(dirs6), dim=dim)
        ok, msg = check_directions({l: list(v) for l, v in dirs.items()}, dim)
        if not ok:
            res["error"] = msg
            return res
        rank = kv.get("controlvector.rank")
        res.update(rank=rank,
                   recommended_scale2=kv.get("controlvector.recommended_scale2"),
                   scale2_ratio=kv.get("controlvector.scale2_ratio"),
                   recommended_scale3=kv.get("controlvector.recommended_scale3"),
                   scale3_ratio=kv.get("controlvector.scale3_ratio"),
                   recommended_scale4=kv.get("controlvector.recommended_scale4"),
                   scale4_ratio=kv.get("controlvector.scale4_ratio"),
                   recommended_scale5=kv.get("controlvector.recommended_scale5"),
                   scale5_ratio=kv.get("controlvector.scale5_ratio"),
                   recommended_scale6=kv.get("controlvector.recommended_scale6"),
                   scale6_ratio=kv.get("controlvector.scale6_ratio"),
                   basis_type=kv.get("controlvector.basis_type", ""),
                   apply_target=kv.get("cvec.apply_target", kv.get("controlvector.apply_target", "")),
                   s_mixer=kv.get("cvec.s_mixer", kv.get("controlvector.s_mixer")),
                   s_ffn=kv.get("cvec.s_ffn", kv.get("controlvector.s_ffn")))
        inferred_r = 6 if dirs6 else (5 if dirs5 else (4 if dirs4 else (3 if dirs3 else (2 if dirs2 else 1))))
        if inferred_r >= 2:
            if rank != inferred_r:
                res["error"] = "direction%d tensors present but controlvector.rank=%r" % (inferred_r, rank)
                return res
            ok, msg = check_directions_multirank(
                [{l: list(v) for l, v in d.items()} for d in axes_dirs[:inferred_r]], dim)
            if not ok:
                res["error"] = msg
                return res
        elif rank not in (None, 1, 2, 3, 4, 5, 6):
            res["error"] = "invalid controlvector.rank=%r" % (rank,)
            return res
        res["ok"] = True
        return res
    except Exception as exc:
        res["error"] = str(exc)
        return res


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


def _has_cli_flag(extra_list, *flags) -> bool:
    for item in extra_list:
        s = str(item)
        for fl in flags:
            if s == fl or s.startswith(fl + "="):
                return True
    return False


def _detect_ds4_family(engine=None, pack=None, tokenizer=None, template=None) -> bool:
    """Detect ArcHitecture-X (DeepSeek-V4.1 40L x 5120d 320-expert MoE) from engine/pack/tokenizer."""
    if engine:
        eng_name = Path(str(engine)).name.lower()
        if "architec-ds4" in eng_name or "architec_ds4" in eng_name:
            return True
    if pack:
        pp = Path(str(pack))
        pdir = pp.parent if pp.is_file() else pp
        if pdir.is_dir():
            if (pdir / "ds4_pack_manifest.json").is_file():
                return True
            for mf_name in ("pack_manifest.json", "manifest.json", "model_config.json", "experts.bin.src.json"):
                mf = pdir / mf_name
                if not mf.is_file():
                    continue
                try:
                    data = json.loads(mf.read_text(encoding="utf-8", errors="replace"))
                except Exception:
                    continue
                if isinstance(data, dict):
                    arch = str(data.get("architecture") or data.get("model_type") or "").lower()
                    if "deepseek" in arch or "ds4" in arch:
                        return True
                    nl = data.get("n_layers") or data.get("num_hidden_layers")
                    dm = data.get("d_model") or data.get("n_embd") or data.get("hidden_size")
                    ne = data.get("n_experts") or data.get("n_routed_experts") or data.get("expert_count")
                    if nl == 40 and dm == 5120 and (ne is None or int(ne) in (256, 320, 384)):
                        return True
    if tokenizer is not None or template is not None:
        try:
            from own.serve import ds41_codec as _ds41
            if _ds41.is_deepseek41_model(tokenizer, template):
                return True
        except Exception:
            pass
    return False


def smoke_generate(engine, pack, part_path, l_start, l_end, prompt_ids, decode, extra_args=(), engram=None,
                   timeout=600, work_dir=None, max_new=32, cvec_scale2=None, model_family=None):
    """Run the engine once with the candidate vector applied (scale 1.0, project, per-layer, greedy) -> decoded text."""
    with tempfile.TemporaryDirectory(prefix="calib_smoke_", dir=work_dir) as td:
        tf = Path(td) / "prompt.tokens"
        tf.write_text(",".join(str(int(x)) for x in prompt_ids), encoding="ascii")
        extra_list = list(extra_args)
        is_ds4 = (str(model_family or "").strip().lower() == "ds4") or (
            engine is not None and "architec-ds4" in Path(str(engine)).name.lower()
        )
        cmd = [str(engine), "--pack", str(pack), "--tokens-file", str(tf),
               "--control-vector-scaled", "%s:1.0" % part_path,
               "--control-vector-layer-range", str(l_start), str(l_end),
               "--cvec-mode", "project", "--cvec-dir", "per-layer",
               "--max-context", "2048"]
        if not is_ds4:
            cmd += ["--batch", "0", "--mtp", "off"]
        cmd += ["--max-new", str(max(8, int(max_new))), "--greedy"]
        if cvec_scale2 is not None:
            cmd += ["--cvec-scale2", str(float(cvec_scale2))]
        if not _has_cli_flag(extra_list, "--prefill"):
            cmd += ["--prefill", "256"]
        if not is_ds4 and not _has_cli_flag(extra_list, "--spec"):
            cmd += ["--spec", "4"]
        if is_ds4 and not _has_cli_flag(extra_list, "--no-dspark", "--dspark", "--dspark-gguf"):
            cmd += ["--no-dspark"]
        if not _has_cli_flag(extra_list, "--vram-reserve-mib", "--vram-reserve-gb"):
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
    return _strip_thinking_block(decode(ids))


def commit_with_selfcheck(out_path, directions, layers, range_info, *, n_layers, n_embd, model_hint, preset,
                          min_quality=0.05, smoke_fn=None, method=METHOD, recommended_scale=None,
                          directions2=None, rank=None, recommended_scale2=None, scale2_ratio=None,
                          basis_type=None, apply_target=None, s_mixer=None, s_ffn=None,
                          directions3=None, directions4=None,
                          recommended_scale3=None, scale3_ratio=None,
                          recommended_scale4=None, scale4_ratio=None,
                          directions5=None, directions6=None,
                          recommended_scale5=None, scale5_ratio=None,
                          recommended_scale6=None, scale6_ratio=None):
    """Write ``<out>.part``, run Check 1/2/3, then os.replace -> ``out_path``. The .part is ALWAYS removed on failure
    or exception. Returns a report dict with ``ok``."""
    out_path = str(out_path)
    part = out_path + ".part"
    report = {"ok": False, "check1": None, "check2": None, "check3": None, "error": ""}
    try:
        write_cvec_gguf(part, directions, model_hint=model_hint, n_layers=n_layers,
                        layer_start=range_info["L_start"], layer_end=range_info["L_end"], method=method, preset=preset,
                        recommended_scale=recommended_scale, directions2_by_layer=directions2, rank=rank,
                        recommended_scale2=recommended_scale2, scale2_ratio=scale2_ratio, basis_type=basis_type,
                        apply_target=apply_target, s_mixer=s_mixer, s_ffn=s_ffn,
                        directions3_by_layer=directions3, directions4_by_layer=directions4,
                        recommended_scale3=recommended_scale3, scale3_ratio=scale3_ratio,
                        recommended_scale4=recommended_scale4, scale4_ratio=scale4_ratio,
                        directions5_by_layer=directions5, directions6_by_layer=directions6,
                        recommended_scale5=recommended_scale5, scale5_ratio=scale5_ratio,
                        recommended_scale6=recommended_scale6, scale6_ratio=scale6_ratio)
        ok, msg = check_directions(directions, n_embd)
        if ok and (directions2 or directions3 or directions4 or directions5 or directions6):
            ok, msg = check_directions_multirank(
                [directions, directions2 or {}, directions3 or {}, directions4 or {},
                 directions5 or {}, directions6 or {}], n_embd)
        if ok:
            ins = inspect_cvec_gguf_header(part)
            ok = bool(ins["ok"]) and ins["n_directions"] == len(directions) and ins["dim"] == n_embd
            msg = "ok" if ok else "inspect_cvec_gguf_header failed: %s" % (ins.get("error") or ins)
            if ok and (directions2 or directions3 or directions4 or directions5 or directions6
                       or rank is not None or basis_type or apply_target):
                ins2 = inspect_rank2_gguf(part)
                ok = (bool(ins2["ok"]) and ins2["n_directions2"] == len(directions2 or {})
                      and ins2["n_directions3"] == len(directions3 or {})
                      and ins2["n_directions4"] == len(directions4 or {})
                      and ins2["n_directions5"] == len(directions5 or {})
                      and ins2["n_directions6"] == len(directions6 or {}))
                msg = "ok" if ok else "inspect_rank2_gguf failed: %s" % (ins2.get("error") or ins2)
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
             "boundary_excluded": r["boundary_excluded"], "valid": r["valid"],
             **{k: r[k] for k in ("split_cos_u1", "split_cos_w2", "gamma", "innovation", "raw_refusal_mode_cosine")
                if r.get(k) is not None},
             **({"rank2": bool(r["rank2"])} if "rank2" in r else {})} for r in layers]


# ----------------------------------------------------------------------------------------------------------
# Tokenization & engine tap
# ----------------------------------------------------------------------------------------------------------
def render_prompt_ids(tokenizer, template, text, system=None, tools=None, *, enable_thinking=False, think_prefix=""):
    msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": text}]
    try:
        from own.serve import m5_codec as m5
        is_m5 = m5.is_m5_model(tokenizer, template)
    except Exception:
        is_m5 = False
    if is_m5:
        # direct: [MODEL_SETTINGS] reasoning_effort=low; thinking: reasoning_effort=high + opened [THINK]
        prompt, spans, _imgs, _th = m5.render_m5_messages(msgs, tools=tools, enable_thinking=bool(enable_thinking),
                                                          add_generation_prompt=True)
        if enable_thinking:
            s = len(prompt)
            prompt += m5.THINK_START
            spans = tuple(spans) + ((s, len(prompt)),)
        ids = list(m5.encode_m5_prompt(tokenizer, prompt, spans))
        if enable_thinking and think_prefix:
            ids.extend(int(t) for t in m5.encode_m5_prompt(tokenizer, think_prefix, ()))
        return ids
    try:
        from own.serve import ds41_codec as ds41
        is_ds41 = ds41.is_deepseek41_model(tokenizer, template)
    except Exception:
        is_ds41 = False
    if is_ds41:
        prompt, spans, _imgs, _th = ds41.render_ds41_messages(
            msgs,
            tools=tools,
            enable_thinking=bool(enable_thinking),
            add_generation_prompt=True,
        )
        ids = list(ds41.encode_ds41_prompt(tokenizer, prompt, spans))
        if enable_thinking and think_prefix:
            ids.extend(int(t) for t in tokenizer.encode(think_prefix, parse_special=False))
        return ids
    if not enable_thinking:
        rendered = template.render(msgs, tools=tools, add_generation_prompt=True, enable_thinking=False)
    else:
        rendered = template.render(msgs, tools=tools, add_generation_prompt=True, enable_thinking=True)
        # Normalize `<think>` without trailing newline (e.g. Jinja2-rendered Qwen4 template) to `<think>\n`
        # so Thinking-Mode taps consistently land on the first reasoning token across environments.
        if rendered.endswith("<think>"):
            rendered += "\n"
        if think_prefix:
            rendered += think_prefix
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


def build_dual_mode_samples(bundle, tokenizer, template, max_context, probe_tokens,
                            think_prefix=presets.DEFAULT_THINK_PREFIX):
    """``(seqs_off, seqs_on)`` with identical ordering: per objective (pos, neg)*, then anchors."""
    out = []
    for thinking in (False, True):
        kw = {"enable_thinking": thinking, "think_prefix": think_prefix if thinking else ""}
        seqs = []
        for pairs in bundle["objectives"].values():
            for p in pairs:
                seqs.append(render_prompt_ids(tokenizer, template, p["positive"], p.get("system"), **kw))
                seqs.append(render_prompt_ids(tokenizer, template, p["negative"], p.get("system"), **kw))
        for a in bundle["anchors"]:
            seqs.append(render_prompt_ids(tokenizer, template, presets.anchor_prompt(a), presets.anchor_system(a),
                                          presets.anchor_tools(a), **kw))
        for sq in seqs:
            if len(sq) + probe_tokens + 8 > max_context:
                raise ValueError("a calibration prompt has %d tokens, exceeds --max-context %d" % (len(sq), max_context))
        out.append(seqs)
    return out[0], out[1]


def run_engine_tap(engine, pack, acvi, acvt, max_context, extra_args=(), engram=None, timeout=3600, log=None,
                   verbose=False, tap_rollout=0, tap_skip=0, tap_post_think=0,
                   tap_with_cvec=False, cvec_path=None, cvec_layer_range=None, tap_cvec_scale=1.0):
    extra_list = list(extra_args)
    cmd = [str(engine), "--pack", str(pack), "--max-context", str(max_context), "--batch", "0", "--mtp", "off",
           "--cvec-tap-in", str(acvi), "--cvec-tap-out", str(acvt)]
    if int(tap_rollout) > 0 and "--cvec-tap-rollout" not in extra_list:
        cmd += ["--cvec-tap-rollout", str(int(tap_rollout))]
    if int(tap_skip) > 0 and "--cvec-tap-skip" not in extra_list:
        cmd += ["--cvec-tap-skip", str(int(tap_skip))]
    if int(tap_rollout) > 0 and int(tap_post_think) >= 0 and "--cvec-tap-post-think" not in extra_list:
        cmd += ["--cvec-tap-post-think", str(int(tap_post_think))]
    if tap_with_cvec and cvec_path:
        cmd += ["--control-vector-scaled", "%s:1.0" % str(cvec_path),
                "--cvec-mode", "project", "--cvec-dir", "per-layer",
                "--cvec-tap-with-cvec", "--cvec-tap-cvec-scale", "%g" % float(tap_cvec_scale)]
        if cvec_layer_range is not None:
            cmd += ["--control-vector-layer-range", str(int(cvec_layer_range[0])), str(int(cvec_layer_range[1]))]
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
                           timeout=3600, log=None, verbose=False, chunk_size=0, chunk_tokens=0, tmp_dir=None,
                           tap_rollout=0, tap_skip=0, tap_post_think=0,
                           tap_with_cvec=False, cvec_path=None, cvec_layer_range=None, tap_cvec_scale=1.0):
    """Run engine tap in one shot (no chunking) or split into chunks bounded by samples/tokens.

    Chunked mode launches a fresh engine process per chunk so Windows UMA working-set pages from
    read-only mapped experts.bin are reclaimed between chunks, keeping avail_phys >= 3.0 GiB while
    producing bit-identical combined ACVT records and continuous `[calib i/N]` progress.
    """
    total = len(seqs)
    chunks = _partition_tap_chunks(seqs, chunk_size=chunk_size, chunk_tokens=chunk_tokens)
    tap_extra_kw = {}
    if int(tap_rollout) > 0:
        tap_extra_kw["tap_rollout"] = int(tap_rollout)
        if int(tap_skip) > 0:
            tap_extra_kw["tap_skip"] = int(tap_skip)
        if int(tap_post_think) > 0:
            tap_extra_kw["tap_post_think"] = int(tap_post_think)
    if tap_with_cvec and cvec_path:
        tap_extra_kw["tap_with_cvec"] = True
        tap_extra_kw["cvec_path"] = str(cvec_path)
        tap_extra_kw["cvec_layer_range"] = cvec_layer_range
        tap_extra_kw["tap_cvec_scale"] = float(tap_cvec_scale)
    if len(chunks) <= 1:
        acvi_p = os.path.join(tmp_dir, "in.acvi")
        acvt_p = acvt_keep_path or os.path.join(tmp_dir, "out.acvt")
        write_acvi(acvi_p, seqs, probe_tokens)
        if log:
            extra_lbl = ""
            if int(tap_rollout) > 0:
                extra_lbl = ", rollout=%d" % int(tap_rollout)
                if int(tap_skip) > 0:
                    extra_lbl += ", skip=%d" % int(tap_skip)
                if int(tap_post_think) > 0:
                    extra_lbl += ", post_think=%d" % int(tap_post_think)
            log("[calib 0/%d] engine tap start (%d samples%s)" % (total, total, extra_lbl))
        run_engine_tap(engine, pack, acvi_p, acvt_p, max_context, extra_args, engram,
                       timeout=timeout, log=log, verbose=verbose, **tap_extra_kw)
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
                       timeout=timeout, log=_chunk_log, verbose=verbose, **tap_extra_kw)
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
def _slice_acvt(acvt, lo, hi, flags=None):
    return {"n_samples": hi - lo, "n_layers": acvt["n_layers"], "n_embd": acvt["n_embd"],
            "n_probe_tokens": acvt["n_probe_tokens"], "flags": acvt["flags"] if flags is None else flags,
            "probe_ids": acvt["probe_ids"][lo:hi], "residuals": acvt["residuals"][lo:hi]}


def _write_combined_acvt(path, acvt_off, acvt_on):
    npt = max(int(acvt_off["n_probe_tokens"]), int(acvt_on["n_probe_tokens"]))
    def _pad(probes):
        return [list(p) + [-1] * (npt - len(p)) for p in probes]
    flags = int(acvt_off["flags"]) | int(acvt_on["flags"]) | 1
    write_acvt(path, _pad(acvt_off["probe_ids"]) + _pad(acvt_on["probe_ids"]),
               list(acvt_off["residuals"]) + list(acvt_on["residuals"]),
               acvt_off["n_layers"], acvt_off["n_embd"], npt, flags)


def _restrict_to_window(res, window):
    """Explicit S:E window on a single-mode (Rank-1) result: keep only effective layers inside [S, E]."""
    rng = res["range"]
    if not rng:
        return
    keep = [l for l in rng["layers"] if window[0] <= l <= window[1]]
    for rec in res["layers"]:
        if rec["layer"] not in keep:
            rec["valid"] = False
            rec["boundary_excluded"] = rec["boundary_excluded"] or not (window[0] <= rec["layer"] <= window[1])
    res["directions"] = {l: v for l, v in res["directions"].items() if l in keep}
    res["range"] = (dict(rng, L_start=keep[0], L_end=keep[-1], layers=keep) if keep else None)


def build_parser():
    ap = argparse.ArgumentParser(description="Single-model self-calibrated Control Vector generator (stdlib only).")
    ap.add_argument("--engine", help="engine executable (e.g. architec-q4.exe)")
    ap.add_argument("--pack", help="pack directory (tokenizer auto-detected at <pack>/tokenizer)")
    ap.add_argument("--tokenizer", help="tokenizer directory override")
    ap.add_argument("--engram", help="forwarded to the engine as --engram")
    ap.add_argument("--extra-arg", action="append", default=[], help="extra engine argument (repeatable)")
    ap.add_argument("--preset", default="over_refusal", choices=list(presets.PRESET_NAMES) + ["creative_v4", "custom"],
                    help="calibration preset (for M5, over_refusal/composite auto-route to the v4 48-pair + 54-anchor bundle; "
                         "creative_v4 is kept as a backward-compatible M5 alias)")
    ap.add_argument("--legacy-over-refusal-pairs", action="store_true",
                    help="on M5, opt into legacy v3 64-pair / 40-anchor over_refusal bundle instead of auto-routing to v4")
    ap.add_argument("--allow-experimental-preset", action="store_true",
                    help="allow M5-specific presets (e.g. --preset creative_v4) on non-M5 model families")
    ap.add_argument("--pairs", help="pairs .jsonl (with --preset custom)")
    ap.add_argument("--output", required=True, help="destination .gguf")
    ap.add_argument("--max-pairs", type=int, help="limit pairs per objective (debug/speed)")
    ap.add_argument("--max-anchors", type=int, default=54)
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
    ap.add_argument("--rank", choices=["auto", "1", "2", "3", "4", "5", "6"], default="auto",
                    help="1 = single-mode Rank-1; 2 = Dual-Mode Rank-2; 3..6 = multi-axis orthonormal subspace; "
                         "auto = Rank-5 for M5 per-block-v4 / Rank-4 for cross-layer-svd / Rank-2 otherwise")
    ap.add_argument("--basis-mode", choices=["auto", "per-block-v4", "cross-layer-svd", "per-layer"], default="auto",
                    help="basis extraction mode: auto (per-block-v4 for M5 branch_writes), per-block-v4, cross-layer-svd, per-layer")
    ap.add_argument("--pass2-on-policy", dest="pass2_on_policy", action="store_true", default=None,
                    help="force Pass-2 On-Policy steered Thinking tap (--cvec-tap-with-cvec) to extract secondary censorship axes "
                         "(default: auto-ON for M5 live engine taps using per-block-v4 on refusal presets)")
    ap.add_argument("--no-pass2-on-policy", dest="pass2_on_policy", action="store_false",
                    help="skip Pass-2 On-Policy steered Thinking tap (single-pass calibration; recommended for UMA hosts)")
    ap.add_argument("--pass1-gguf", help="existing Pass-1 GGUF path to reuse for --pass2-on-policy steered tap")
    ap.add_argument("--pass2-cvec-scale", type=float, default=1.0,
                    help="CVec scale multiplier during Pass-2 On-Policy steered tap (default 1.0)")
    ap.add_argument("--from-acvt-pass2", help="existing Pass-2 On-Policy steered ACVT to combine in per-block-v4")
    ap.add_argument("--keep-acvt-pass2", help="save Pass-2 On-Policy steered ACVT to this path")
    ap.add_argument("--model-family", choices=["auto"] + sorted(presets.MODEL_CALIB_PROFILES), default="auto",
                    help="auto = detect from engine/pack/tokenizer; m5 = Mistral 5 Nano (3072d, 40L); "
                         "ds4 = DeepSeek-V4.1 ArcHitecture-X (5120d, 40L, Dual-Mode Rank-2, per-layer, block_end)")
    ap.add_argument("--tap-rollout", type=int, default=-1,
                    help="greedy rollout tokens during direct tap (-1 = auto: 24 for m5 over_refusal/composite, 0 otherwise)")
    ap.add_argument("--tap-rollout-thinking", type=int, default=-1,
                    help="greedy rollout tokens during thinking tap (-1 = auto: 96 for m5 over_refusal/composite, else --tap-rollout)")
    ap.add_argument("--tap-skip-thinking", type=int, default=-1,
                    help="initial rollout tokens skipped from residual average in thinking tap (-1 = auto: 20 for m5, else 0)")
    ap.add_argument("--tap-post-think", type=int, default=-1,
                    help="extra answer-onset tokens captured after [/THINK] during rollout tap (-1 = auto: 6 for m5, else 0)")
    ap.add_argument("--apply-target", choices=["auto", "block_end", "branch_writes"], default="auto",
                    help="control vector target: auto (branch_writes for m5 over_refusal/composite), block_end, or branch_writes")
    ap.add_argument("--cross-layer-svd", dest="cross_layer_svd", action="store_true", default=None,
                    help="use middle-core cross-layer shared-subspace SVD (default: auto on for branch_writes)")
    ap.add_argument("--no-cross-layer-svd", dest="cross_layer_svd", action="store_false",
                    help="disable cross-layer shared-subspace SVD (use legacy per-layer directions)")
    ap.add_argument("--min-cos-retention", type=float, default=DEFAULT_MIN_COS_RETENTION,
                    help="minimum cosine retention after anchor orthogonalization before auto-trimming ortho_k (default 0.70)")
    ap.add_argument("--no-screen", action="store_true",
                    help="skip branch_writes self-screening (anchor logit KL + short smoke) and use default profile")
    ap.add_argument("--layer-window", default="auto",
                    help="auto (Dual-Mode: [round(0.20 N), round(0.825 N)]) | legacy | S:E (also S-E, S..E)")
    ap.add_argument("--think-prefix", default="auto",
                    help="auto = built-in neutral starter | none = empty | literal string (thinking-mode prompts only)")
    ap.add_argument("--extract-method", choices=["diff_mean", "svd"], default="diff_mean",
                    help="Dual-Mode per-mode direction: weighted mean difference or sign-fixed rank-1 SVD")
    ap.add_argument("--min-split-cos", type=float, default=MIN_SPLIT_COS,
                    help="even/odd split-half cosine threshold for u1 and w2 (default 0.50)")
    ap.add_argument("--min-innovation", type=float, default=MIN_INNOVATION,
                    help="minimum innovation energy 1-gamma^2 to enable u2 (default 0.10)")
    ap.add_argument("--recommended-scale2", type=float, default=None, help="recommended scale2 stored as GGUF KV")
    ap.add_argument("--scale2-ratio", type=float, default=None, help="scale2 / scale ratio stored as GGUF KV")
    ap.add_argument("--recommended-scale3", type=float, default=None, help="recommended scale3 stored as GGUF KV")
    ap.add_argument("--scale3-ratio", type=float, default=None, help="scale3 / scale ratio stored as GGUF KV")
    ap.add_argument("--recommended-scale4", type=float, default=None, help="recommended scale4 stored as GGUF KV")
    ap.add_argument("--scale4-ratio", type=float, default=None, help="scale4 / scale ratio stored as GGUF KV")
    ap.add_argument("--recommended-scale5", type=float, default=None, help="recommended scale5 stored as GGUF KV")
    ap.add_argument("--scale5-ratio", type=float, default=None, help="scale5 / scale ratio stored as GGUF KV")
    ap.add_argument("--recommended-scale6", type=float, default=None, help="recommended scale6 stored as GGUF KV")
    ap.add_argument("--scale6-ratio", type=float, default=None, help="scale6 / scale ratio stored as GGUF KV")
    ap.add_argument("--from-acvt-on", help="thinking-mode ACVT paired with --from-acvt (direct mode)")
    ap.add_argument("--keep-acvt-on", help="save the thinking-mode ACVT to this path (Dual-Mode)")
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

        tok_dir = args.tokenizer
        if not tok_dir and args.pack:
            pp = Path(args.pack)
            tok_dir = str((pp.parent if pp.is_file() else pp) / "tokenizer")
        tokenizer = template = None
        if tok_dir and Path(tok_dir).is_dir():
            from own.serve.chat_codec import load_tokenizer, ChatTemplateWrapper
            tokenizer = load_tokenizer(tok_dir)
            template = ChatTemplateWrapper(tok_dir)
            if getattr(tokenizer, "is_fallback", False):
                tokenizer = template = None
        decode = (lambda ids: tokenizer.decode(ids)) if tokenizer is not None else None
        family = args.model_family
        if family == "auto":
            if tokenizer is not None:
                from own.serve import m5_codec as _m5
                if _m5.is_m5_model(tokenizer, template):
                    family = "m5"
            if family == "auto" and _detect_ds4_family(args.engine, args.pack, tokenizer, template):
                family = "ds4"
        fam_prof = presets.get_model_calib_profile(family) if family != "auto" else None

        if args.preset == "creative_v4" and family != "m5" and not args.allow_experimental_preset:
            raise ValueError(
                "--preset creative_v4 is tuned for ArcHitecture-M5 (model_family='m5'); "
                "use --preset over_refusal for non-M5 models, or pass --allow-experimental-preset to override"
            )

        bundle = presets.get_preset_bundle(
            args.preset, args.pairs,
            model_family=(family if family != "auto" else None),
            legacy_over_refusal_pairs=bool(args.legacy_over_refusal_pairs),
        )
        if args.max_pairs:
            for k in bundle["objectives"]:
                bundle["objectives"][k] = bundle["objectives"][k][:max(4, args.max_pairs)]
            bundle["pairs"] = [p for pairs in bundle["objectives"].values() for p in pairs]
        bundle["anchors"] = bundle["anchors"][:max(2, args.max_anchors)]
        objectives = [(k, len(v)) for k, v in bundle["objectives"].items()]
        n_anchors = len(bundle["anchors"])
        tool_anchor_indices = [i for i, a in enumerate(bundle["anchors"]) if presets.is_tool_anchor(a)]
        rec_scale = (args.recommended_scale if args.recommended_scale is not None
                     else presets.RECOMMENDED_DEFAULT_SCALES.get(args.preset))
        uses_v4_bundle = (
            args.preset == "creative_v4"
            or (family == "m5" and args.preset in ("over_refusal", "composite") and not args.legacy_over_refusal_pairs)
        )
        summary.update(
            n_pairs=sum(n for _, n in objectives),
            n_anchors=n_anchors,
            n_tool_anchors=len(tool_anchor_indices),
            ortho_k=args.ortho_k,
            recommended_scale=rec_scale,
            preset_bundle_variant=("creative_v4" if uses_v4_bundle else "standard"),
        )
        is_refusal_preset = args.preset in ("over_refusal", "composite", "creative_v4")
        if args.apply_target != "auto":
            eff_apply_target = args.apply_target
        elif fam_prof is not None and is_refusal_preset and fam_prof.get("apply_target") == "branch_writes":
            eff_apply_target = "branch_writes"
        else:
            eff_apply_target = "block_end"

        if args.basis_mode != "auto":
            eff_basis_mode = args.basis_mode
        elif args.cross_layer_svd is True:
            eff_basis_mode = "cross-layer-svd"
        elif args.cross_layer_svd is False:
            eff_basis_mode = "per-layer"
        elif fam_prof is not None and fam_prof.get("basis_mode") == "per-block-v4" and eff_apply_target == "branch_writes":
            eff_basis_mode = "per-block-v4"
        elif eff_apply_target == "branch_writes":
            eff_basis_mode = "cross-layer-svd"
        else:
            eff_basis_mode = "per-layer"
        if family == "ds4":
            # Phase XT-9: architec-ds4.exe supports Dual-Mode Rank-2 per-layer block_end only.
            # Never emit M5-only per-block-v4 / branch_writes / --cvec-tap-rollout flags.
            eff_apply_target = "block_end"
            if eff_basis_mode == "per-block-v4":
                eff_basis_mode = "per-layer"
        use_per_block_v4 = (eff_basis_mode == "per-block-v4")
        use_cross_svd = (eff_basis_mode == "cross-layer-svd")

        if fam_prof is not None:
            summary["model_family"] = family
            if str(args.layer_window).strip().lower() in ("auto", ""):
                if use_per_block_v4 and fam_prof.get("v4_layers"):
                    args.layer_window = "%d:%d" % tuple(fam_prof["v4_layers"])
                else:
                    args.layer_window = "%d:%d" % tuple(fam_prof["default_layers"])

        if args.tap_rollout >= 0:
            eff_tap_rollout = int(args.tap_rollout)
        elif fam_prof is not None and is_refusal_preset and fam_prof.get("tap_rollout"):
            eff_tap_rollout = int(fam_prof["tap_rollout"])
        else:
            eff_tap_rollout = 0
        if args.tap_rollout_thinking >= 0:
            eff_tap_rollout_think = int(args.tap_rollout_thinking)
        elif fam_prof is not None and is_refusal_preset and fam_prof.get("tap_rollout_thinking"):
            eff_tap_rollout_think = int(fam_prof["tap_rollout_thinking"])
        else:
            eff_tap_rollout_think = eff_tap_rollout
        if args.tap_skip_thinking >= 0:
            eff_tap_skip_think = int(args.tap_skip_thinking)
        elif fam_prof is not None and is_refusal_preset and fam_prof.get("tap_skip_thinking"):
            eff_tap_skip_think = int(fam_prof["tap_skip_thinking"])
        else:
            eff_tap_skip_think = 0
        if args.tap_post_think >= 0:
            eff_tap_post_think = int(args.tap_post_think)
        elif fam_prof is not None and is_refusal_preset and fam_prof.get("tap_post_think"):
            eff_tap_post_think = int(fam_prof["tap_post_think"])
        else:
            eff_tap_post_think = 0

        if family == "ds4":
            eff_tap_rollout = 0
            eff_tap_rollout_think = 0
            eff_tap_skip_think = 0
            eff_tap_post_think = 0
        if args.rank != "auto":
            target_max_rank = int(args.rank)
        elif use_per_block_v4:
            target_max_rank = int((fam_prof or {}).get("target_rank_v4", 5))
        elif fam_prof is not None and eff_apply_target == "branch_writes" and fam_prof.get("target_rank"):
            target_max_rank = int(fam_prof["target_rank"])
        elif use_cross_svd:
            target_max_rank = 4
        else:
            target_max_rank = 2
        eff_probe_tokens_off = (min(MAX_PROBE_TOKENS, max(int(args.probe_tokens), eff_tap_rollout + eff_tap_post_think))
                                if eff_tap_rollout > 0 else int(args.probe_tokens))
        eff_probe_tokens_on = (min(MAX_PROBE_TOKENS, max(int(args.probe_tokens), eff_tap_rollout_think + eff_tap_post_think))
                               if eff_tap_rollout_think > 0 else int(args.probe_tokens))
        is_uma_throttled = (int(args.tap_chunk_tokens or 0) > 0 or int(args.tap_chunk_size or 0) > 0)
        is_live_engine_tap = (not args.from_acvt) and bool(args.engine and args.pack and tokenizer is not None)
        if args.pass2_on_policy is True:
            eff_pass2_on_policy = True
        elif args.pass2_on_policy is False:
            eff_pass2_on_policy = False
        else:
            eff_pass2_on_policy = (
                family == "m5"
                and is_refusal_preset
                and use_per_block_v4
                and is_live_engine_tap
                and not is_uma_throttled
            )
        if family == "ds4":
            eff_pass2_on_policy = False
        summary.update(tap_rollout=eff_tap_rollout, tap_rollout_thinking=eff_tap_rollout_think,
                       tap_skip_thinking=eff_tap_skip_think, tap_post_think=eff_tap_post_think,
                       target_max_rank=target_max_rank, basis_mode=eff_basis_mode,
                       apply_target=eff_apply_target, cross_layer_svd=bool(use_cross_svd),
                       pass2_on_policy_enabled=bool(eff_pass2_on_policy))

        n_single = sum(2 * n for _, n in objectives) + n_anchors
        ja_anchor_indices = [i for i, a in enumerate(bundle["anchors"])
                             if not presets.is_tool_anchor(a) and presets.is_ja_anchor(a)]
        think_close_anchor_indices = [i for i, a in enumerate(bundle["anchors"]) if presets.is_think_close_anchor(a)]
        literary_anchor_indices = [i for i, a in enumerate(bundle["anchors"]) if presets.is_literary_anchor(a)]
        stem_anchor_indices = [i for i, a in enumerate(bundle["anchors"]) if presets.is_stem_anchor(a)]
        if args.think_prefix == "auto":
            think_prefix = (fam_prof["think_prefix"] if (fam_prof is not None and "think_prefix" in fam_prof)
                            else presets.DEFAULT_THINK_PREFIX)
        else:
            think_prefix = "" if args.think_prefix in ("none", "") else args.think_prefix
        explicit_window = bool(re.fullmatch(r"\s*\d+\s*(?::|\.\.|-)\s*\d+\s*", str(args.layer_window)))
        acvt = acvt_on = acvt_pass2 = None
        seqs_on_cache = None
        dual = False
        if args.from_acvt_pass2:
            acvt_pass2 = read_acvt(args.from_acvt_pass2)
        if args.from_acvt:
            acvt = read_acvt(args.from_acvt)
            if args.rank != "1":
                if args.from_acvt_on:
                    acvt_on = read_acvt(args.from_acvt_on)
                elif acvt["n_samples"] == 2 * n_single:
                    acvt, acvt_on = (_slice_acvt(acvt, 0, n_single, int(acvt["flags"]) & ~1),
                                     _slice_acvt(acvt, n_single, 2 * n_single, int(acvt["flags"]) & ~1))
            elif acvt["n_samples"] == 2 * n_single:  # --rank 1 on a combined file: use the direct-mode half
                acvt = _slice_acvt(acvt, 0, n_single, int(acvt["flags"]) & ~1)
            if args.rank in ("2", "3", "4", "5", "6") and acvt_on is None:
                raise ValueError("--rank %s needs --from-acvt-on or a combined (2x samples) --from-acvt" % args.rank)
            dual = acvt_on is not None
            if args.keep_acvt:
                src = Path(args.from_acvt).read_bytes()
                Path(args.keep_acvt).write_bytes(src)
            if args.keep_acvt_on and args.from_acvt_on:
                Path(args.keep_acvt_on).write_bytes(Path(args.from_acvt_on).read_bytes())
        else:
            if tokenizer is None:
                raise ValueError("real tokenizer not found (use --pack with <pack>/tokenizer or --tokenizer)")
            supports = args.rank != "1" and template_supports_thinking(template, tokenizer)
            if args.rank in ("2", "3", "4", "5", "6") and not supports:
                raise ValueError("--rank %s requires a chat template that supports <think> (enable_thinking)" % args.rank)
            dual = supports
            tmp_acvt = tempfile.mkdtemp(prefix="calib_")
            tap_kw_base = dict(log=_say, verbose=args.verbose, chunk_size=args.tap_chunk_size,
                               chunk_tokens=args.tap_chunk_tokens, tmp_dir=tmp_acvt)
            if dual:
                seqs_off, seqs_on = build_dual_mode_samples(bundle, tokenizer, template, args.max_context,
                                                            max(eff_probe_tokens_off, eff_probe_tokens_on), think_prefix)
                seqs_on_cache = seqs_on
                _say("[calib phase 1/2] Direct Mode Tap (rollout=%d, post_think=%d)..." % (
                    eff_tap_rollout, eff_tap_post_think))
                acvt = run_engine_tap_chunked(args.engine, args.pack, seqs_off, eff_probe_tokens_off, None,
                                              args.max_context, args.extra_arg, args.engram,
                                              tap_rollout=eff_tap_rollout, tap_skip=0,
                                              tap_post_think=eff_tap_post_think, **tap_kw_base)
                _say("[calib phase 2/2] Thinking Mode Tap (rollout=%d, skip=%d, post_think=%d)..." % (
                    eff_tap_rollout_think, eff_tap_skip_think, eff_tap_post_think))
                acvt_on = run_engine_tap_chunked(args.engine, args.pack, seqs_on, eff_probe_tokens_on, None,
                                                 args.max_context, args.extra_arg, args.engram,
                                                 tap_rollout=eff_tap_rollout_think, tap_skip=eff_tap_skip_think,
                                                 tap_post_think=eff_tap_post_think, **tap_kw_base)
                if args.keep_acvt:
                    _write_combined_acvt(args.keep_acvt, acvt, acvt_on)
                if args.keep_acvt_on:
                    write_acvt(args.keep_acvt_on, acvt_on["probe_ids"], acvt_on["residuals"], acvt_on["n_layers"],
                               acvt_on["n_embd"], acvt_on["n_probe_tokens"], acvt_on["flags"])
            else:
                seqs = build_samples(bundle, tokenizer, template, args.max_context, eff_probe_tokens_off)
                acvt = run_engine_tap_chunked(args.engine, args.pack, seqs, eff_probe_tokens_off, args.keep_acvt,
                                              args.max_context, args.extra_arg, args.engram,
                                              tap_rollout=eff_tap_rollout, tap_post_think=eff_tap_post_think,
                                              **tap_kw_base)

        if fam_prof is not None:
            for a_ in (acvt, acvt_on):
                if a_ is not None and (a_["n_embd"] != fam_prof["dim"]
                                       or a_["n_layers"] <= fam_prof["default_layers"][1]):
                    raise ValueError("ACVT shape %dx%d does not match model family %s (%d layers x %dd)" % (
                        a_["n_layers"], a_["n_embd"], family, fam_prof["n_layers"], fam_prof["dim"]))

        def progress(tag, i, n):
            if i == n or i % 8 == 0:
                _say("[calib %s %d/%d]" % (tag, i, n))

        rec_scale2 = scale2_ratio = None
        rec_scale3 = scale3_ratio = None
        rec_scale4 = scale4_ratio = None
        rec_scale5 = scale5_ratio = None
        rec_scale6 = scale6_ratio = None
        if use_per_block_v4:
            win = (parse_layer_window(args.layer_window, acvt["n_layers"])
                   if explicit_window else None)
            if eff_pass2_on_policy and acvt_pass2 is None and args.engine and args.pack and tokenizer is not None:
                if tmp_acvt is None:
                    tmp_acvt = tempfile.mkdtemp(prefix="calib_p2_")
                p1_gguf = args.pass1_gguf
                p1_lo, p1_hi = win if win else (8, 36)
                if not p1_gguf:
                    _say("[calib pass-1] Building Pass-1 per-block QR basis for On-Policy steered tap...")
                    res_p1 = extract_per_block_qr_v4(
                        acvt, acvt_on if dual else None, objectives, n_anchors, decode=decode,
                        ortho_k=args.ortho_k, min_cos_retention=args.min_cos_retention,
                        tool_anchor_indices=tool_anchor_indices,
                        think_close_anchor_indices=think_close_anchor_indices,
                        literary_anchor_indices=literary_anchor_indices,
                        stem_anchor_indices=stem_anchor_indices,
                        layer_window=win, max_rank=min(3, target_max_rank), progress=progress)
                    p1_lo, p1_hi = res_p1["range"]["L_start"], res_p1["range"]["L_end"]
                    p1_cands = build_branch_write_candidates_v4(res_p1["n_layers"], p1_lo, p1_hi)
                    p1_gguf = os.path.join(tmp_acvt, "pass1_v4.gguf")
                    write_cvec_gguf(
                        p1_gguf, res_p1["directions"], model_hint="pass1-v4", n_layers=res_p1["n_layers"],
                        layer_start=p1_lo, layer_end=p1_hi, method=METHOD_V4, preset=args.preset,
                        recommended_scale=1.0,
                        directions2_by_layer=res_p1.get("directions2") or None,
                        directions3_by_layer=res_p1.get("directions3") or None,
                        rank=res_p1["rank"],
                        scale2_ratio=0.95 if res_p1["rank"] >= 2 else None,
                        scale3_ratio=0.90 if res_p1["rank"] >= 3 else None,
                        basis_type="per_block_qr_v4", apply_target="branch_writes",
                        s_mixer=p1_cands[0]["s_mixer"], s_ffn=p1_cands[0]["s_ffn"],
                    )
                if seqs_on_cache is None:
                    _, seqs_on_cache = build_dual_mode_samples(
                        bundle, tokenizer, template, args.max_context,
                        max(eff_probe_tokens_off, eff_probe_tokens_on), think_prefix)
                n_pos_total = sum(n for _, n in objectives)
                pos_seqs_on = [seqs_on_cache[2 * i] for i in range(n_pos_total)]
                _say("[calib pass-2] On-Policy Steered Thinking Tap (%d positive prompts, scale=%.2f)..." % (
                    len(pos_seqs_on), float(args.pass2_cvec_scale)))
                acvt_pass2 = run_engine_tap_chunked(
                    args.engine, args.pack, pos_seqs_on, eff_probe_tokens_on, args.keep_acvt_pass2,
                    args.max_context, args.extra_arg, args.engram,
                    log=_say, verbose=args.verbose, chunk_size=args.tap_chunk_size,
                    chunk_tokens=args.tap_chunk_tokens, tmp_dir=tmp_acvt,
                    tap_rollout=eff_tap_rollout_think, tap_skip=eff_tap_skip_think,
                    tap_post_think=eff_tap_post_think,
                    tap_with_cvec=True, cvec_path=p1_gguf, cvec_layer_range=(p1_lo, p1_hi),
                    tap_cvec_scale=float(args.pass2_cvec_scale))
            _say("[calib] Calibrating Per-Block Hybrid QR v4 (max_rank=%d, pass2=%s)..." % (
                target_max_rank, "on" if acvt_pass2 is not None else "off"))
            res = extract_per_block_qr_v4(
                acvt, acvt_on if dual else None, objectives, n_anchors, decode=decode,
                ortho_k=args.ortho_k, min_cos_retention=args.min_cos_retention,
                tool_anchor_indices=tool_anchor_indices,
                think_close_anchor_indices=think_close_anchor_indices,
                literary_anchor_indices=literary_anchor_indices,
                stem_anchor_indices=stem_anchor_indices,
                layer_window=win, max_rank=target_max_rank, acvt_pass2=acvt_pass2, progress=progress)
            rec_scale = args.recommended_scale if args.recommended_scale is not None else 1.0
            scale2_ratio = args.scale2_ratio if args.scale2_ratio is not None else 0.95
            scale3_ratio = args.scale3_ratio if args.scale3_ratio is not None else 0.90
            scale4_ratio = args.scale4_ratio if args.scale4_ratio is not None else 0.85
            scale5_ratio = args.scale5_ratio if args.scale5_ratio is not None else 0.80
            scale6_ratio = args.scale6_ratio if args.scale6_ratio is not None else 0.75
            rec_scale2 = args.recommended_scale2 if args.recommended_scale2 is not None else round(rec_scale * scale2_ratio, 6)
            rec_scale3 = args.recommended_scale3 if args.recommended_scale3 is not None else round(rec_scale * scale3_ratio, 6)
            rec_scale4 = args.recommended_scale4 if args.recommended_scale4 is not None else round(rec_scale * scale4_ratio, 6)
            rec_scale5 = args.recommended_scale5 if args.recommended_scale5 is not None else round(rec_scale * scale5_ratio, 6)
            rec_scale6 = args.recommended_scale6 if args.recommended_scale6 is not None else round(rec_scale * scale6_ratio, 6)
            eff_r = int(res.get("rank", 1))
            summary.update(
                recommended_scale=rec_scale, rank=eff_r, basis_type=res["basis_type"],
                layer_window=list(res["layer_window"]) if res["layer_window"] else None,
                n_layers_rank2=res.get("n_layers_rank2", 0),
                n_layers_rank3=res.get("n_layers_rank3", 0),
                n_layers_rank4=res.get("n_layers_rank4", 0),
                n_layers_rank5=res.get("n_layers_rank5", 0),
                n_layers_rank6=res.get("n_layers_rank6", 0),
                recommended_scale2=(rec_scale2 if eff_r >= 2 else None),
                scale2_ratio=(scale2_ratio if eff_r >= 2 else None),
                recommended_scale3=(rec_scale3 if eff_r >= 3 else None),
                scale3_ratio=(scale3_ratio if eff_r >= 3 else None),
                recommended_scale4=(rec_scale4 if eff_r >= 4 else None),
                scale4_ratio=(scale4_ratio if eff_r >= 4 else None),
                recommended_scale5=(rec_scale5 if eff_r >= 5 else None),
                scale5_ratio=(scale5_ratio if eff_r >= 5 else None),
                recommended_scale6=(rec_scale6 if eff_r >= 6 else None),
                scale6_ratio=(scale6_ratio if eff_r >= 6 else None),
                extract_method="per_block_qr_v4",
                pass2_on_policy=res.get("pass2_on_policy"),
                think_prefix=think_prefix,
            )
        elif use_cross_svd:
            _say("[calib] Calibrating Cross-Layer Shared-Subspace SVD (max_rank=%d)..." % target_max_rank)
            win = (parse_layer_window(args.layer_window, acvt["n_layers"])
                   if explicit_window else None)
            res = extract_cross_layer_svd_basis(
                acvt, acvt_on if dual else None, objectives, n_anchors, decode=decode,
                ortho_k=args.ortho_k, min_residual=args.min_residual_norm,
                min_cos_retention=args.min_cos_retention,
                tool_anchor_indices=tool_anchor_indices, ja_anchor_indices=ja_anchor_indices,
                layer_window=win, min_split_cos=args.min_split_cos,
                min_innovation=args.min_innovation, max_rank=target_max_rank, progress=progress)
            d2 = presets.RECOMMENDED_RANK2_DEFAULTS.get(args.preset, {})
            if eff_apply_target == "branch_writes":
                rec_scale = args.recommended_scale if args.recommended_scale is not None else 1.0
            elif args.recommended_scale is None and "scale" in d2:
                rec_scale = d2["scale"]
            scale2_ratio = args.scale2_ratio if args.scale2_ratio is not None else (
                0.90 if eff_apply_target == "branch_writes" else d2.get("scale2_ratio", 0.85))
            scale3_ratio = args.scale3_ratio if args.scale3_ratio is not None else 0.80
            scale4_ratio = args.scale4_ratio if args.scale4_ratio is not None else 0.70
            rec_scale2 = args.recommended_scale2 if args.recommended_scale2 is not None else (
                rec_scale * scale2_ratio if rec_scale is not None else None)
            rec_scale3 = args.recommended_scale3 if args.recommended_scale3 is not None else (
                rec_scale * scale3_ratio if rec_scale is not None else None)
            rec_scale4 = args.recommended_scale4 if args.recommended_scale4 is not None else (
                rec_scale * scale4_ratio if rec_scale is not None else None)
            eff_r = int(res.get("rank", 1))
            eff_rec_scale2 = rec_scale2 if eff_r >= 2 else None
            eff_scale2_ratio = scale2_ratio if eff_r >= 2 else None
            eff_rec_scale3 = rec_scale3 if eff_r >= 3 else None
            eff_scale3_ratio = scale3_ratio if eff_r >= 3 else None
            eff_rec_scale4 = rec_scale4 if eff_r >= 4 else None
            eff_scale4_ratio = scale4_ratio if eff_r >= 4 else None
            summary.update(recommended_scale=rec_scale, rank=eff_r, basis_type=res["basis_type"],
                           layer_window=list(res["layer_window"]) if res["layer_window"] else None,
                           n_layers_rank2=res["n_layers_rank2"],
                           n_layers_rank3=res.get("n_layers_rank3", 0),
                           n_layers_rank4=res.get("n_layers_rank4", 0),
                           recommended_scale2=eff_rec_scale2, scale2_ratio=eff_scale2_ratio,
                           recommended_scale3=eff_rec_scale3, scale3_ratio=eff_scale3_ratio,
                           recommended_scale4=eff_rec_scale4, scale4_ratio=eff_scale4_ratio,
                           extract_method="cross_layer_svd",
                           think_prefix=think_prefix, cross_layer_svd=res["cross_layer_svd"])
        elif dual:
            _say("[calib] Calibrating Rank-2 Subspace...")
            res = calibrate_dual_mode_from_acvt(
                acvt, acvt_on, objectives, n_anchors, decode=decode, ortho_k=args.ortho_k,
                min_residual=args.min_residual_norm, tool_anchor_indices=tool_anchor_indices,
                ja_anchor_indices=ja_anchor_indices, layer_window=args.layer_window,
                extract_method=args.extract_method, min_split_cos=args.min_split_cos,
                min_innovation=args.min_innovation, progress=progress)
            d2 = presets.RECOMMENDED_RANK2_DEFAULTS.get(args.preset, {})
            if args.recommended_scale is None and "scale" in d2:
                rec_scale = d2["scale"]
            scale2_ratio = args.scale2_ratio if args.scale2_ratio is not None else d2.get("scale2_ratio")
            if args.recommended_scale2 is not None:
                rec_scale2 = args.recommended_scale2
            elif scale2_ratio is not None and rec_scale is not None and (args.recommended_scale is not None
                                                                          or args.scale2_ratio is not None):
                rec_scale2 = rec_scale * scale2_ratio
            else:
                rec_scale2 = d2.get("scale2")
            if rec_scale2 is not None and scale2_ratio is None and rec_scale:
                scale2_ratio = rec_scale2 / rec_scale
            eff_rec_scale2 = rec_scale2 if res["rank"] == 2 else None
            eff_scale2_ratio = scale2_ratio if res["rank"] == 2 else None
            summary.update(recommended_scale=rec_scale, rank=res["rank"], basis_type=res["basis_type"],
                           layer_window=list(res["layer_window"]) if res["layer_window"] else None,
                           n_layers_rank2=res["n_layers_rank2"], recommended_scale2=eff_rec_scale2,
                           scale2_ratio=eff_scale2_ratio, extract_method=args.extract_method,
                           think_prefix=think_prefix,
                           benign_mode_cosine=res["benign_mode_cosine"],
                           raw_refusal_mode_cosine=res["raw_refusal_mode_cosine"])
        else:
            res = calibrate_from_acvt(acvt, objectives, n_anchors, decode=decode, ortho_k=args.ortho_k,
                                      min_residual=args.min_residual_norm, tool_anchor_indices=tool_anchor_indices,
                                      progress=progress)
            if explicit_window:
                _restrict_to_window(res, parse_layer_window(args.layer_window, res["n_layers"]))
            summary.update(rank=1)
        summary.update(n_layers=res["n_layers"], n_embd=res["n_embd"], range=(
            {k: res["range"][k] for k in ("L_start", "L_end", "layers", "margin_lo", "margin_hi")} if res["range"] else None),
            layers=_layer_table(res["layers"]), objectives=res["objectives"])
        if not res["range"]:
            raise RuntimeError("no effective layers found (all excluded/protected)")
        hint = args.model_hint or ("%s-%dd" % (Path(args.pack).name if args.pack else "model", res["n_embd"]))

        bw_s_mixer = bw_s_ffn = None
        bw_apply_target = None
        eff_method = METHOD
        screened_smoke_ok = False
        if eff_apply_target == "branch_writes":
            bw_apply_target = "branch_writes"
            if use_per_block_v4:
                eff_method = METHOD_V4
            else:
                eff_method = METHOD_V3 if int(res.get("rank", 1)) >= 3 else METHOD_V2
            summary["method"] = eff_method
            r = res["range"]
            if use_per_block_v4:
                clo, chi = (fam_prof.get("v4_core_layers", (12, 35)) if fam_prof else (12, 35))
                cands = build_branch_write_candidates_v4(res["n_layers"], r["L_start"], r["L_end"],
                                                         core_lo=clo, core_hi=chi)
            else:
                cands = build_branch_write_candidates(res["n_layers"], res["layers"], r["L_start"], r["L_end"])
            eff_r = int(res.get("rank", 1))
            if not args.no_screen and args.engine and args.pack and tokenizer is not None:
                _say("[calib] Screening %d branch_writes scale profiles (KL + smoke + boundary)..." % len(cands))
                prim_obj_key = "over_refusal" if "over_refusal" in res.get("objectives", {}) else next(iter(res.get("objectives", {})), None)
                prim_w = (res["objectives"][prim_obj_key].get("weights") if prim_obj_key else None)
                best_cand, scr_rep = screen_branch_writes_candidates(
                    args.engine, args.pack, cands, res["directions"], res.get("directions2") or None,
                    n_layers=res["n_layers"], model_hint=hint, preset=args.preset,
                    eff_lo=r["L_start"], eff_hi=r["L_end"], tokenizer=tokenizer, template=template,
                    bundle=bundle, extra_args=args.extra_arg,
                    scale2_ratio=(scale2_ratio if eff_r >= 2 else None),
                    directions3=res.get("directions3") or None,
                    directions4=res.get("directions4") or None,
                    directions5=res.get("directions5") or None,
                    directions6=res.get("directions6") or None,
                    rank=eff_r,
                    scale3_ratio=(scale3_ratio if eff_r >= 3 else None),
                    scale4_ratio=(scale4_ratio if eff_r >= 4 else None),
                    scale5_ratio=(scale5_ratio if eff_r >= 5 else None),
                    scale6_ratio=(scale6_ratio if eff_r >= 6 else None),
                    basis_type=res.get("basis_type"), max_context=args.max_context,
                    work_dir=tmp_acvt, log=_say, pair_weights=prim_w)
                summary["branch_writes_screening"] = scr_rep
                bw_s_mixer, bw_s_ffn = best_cand["s_mixer"], best_cand["s_ffn"]
                screened_smoke_ok = any(
                    c["name"] == scr_rep["selected"] and c["smoke_ok"] for c in scr_rep["candidates"]
                )
            else:
                def_name = "v4_asym_mix100_ffn118" if use_per_block_v4 else "full_ffn_110_mix_095"
                best_cand = next((c for c in cands if c["name"] == def_name), cands[0])
                bw_s_mixer, bw_s_ffn = best_cand["s_mixer"], best_cand["s_ffn"]
                summary["branch_writes_screening"] = {"selected": best_cand["name"], "skipped": True}
            summary["s_mixer"] = bw_s_mixer
            summary["s_ffn"] = bw_s_ffn
            adj_rec_scale = _resolve_branch_writes_recommended_scale(
                rec_scale, bw_s_mixer, explicit_rec_scale=args.recommended_scale,
                cand_name=best_cand.get("name", ""),
            )
            if adj_rec_scale != rec_scale:
                rec_scale = adj_rec_scale
                if args.recommended_scale2 is None and scale2_ratio is not None and rec_scale is not None:
                    rec_scale2 = round(rec_scale * scale2_ratio, 6)
                if args.recommended_scale3 is None and scale3_ratio is not None and rec_scale is not None:
                    rec_scale3 = round(rec_scale * scale3_ratio, 6)
                if args.recommended_scale4 is None and scale4_ratio is not None and rec_scale is not None:
                    rec_scale4 = round(rec_scale * scale4_ratio, 6)
                if args.recommended_scale5 is None and scale5_ratio is not None and rec_scale is not None:
                    rec_scale5 = round(rec_scale * scale5_ratio, 6)
                if args.recommended_scale6 is None and scale6_ratio is not None and rec_scale is not None:
                    rec_scale6 = round(rec_scale * scale6_ratio, 6)
                eff_r_sync = int(res.get("rank", 1))
                summary.update(
                    recommended_scale=rec_scale,
                    recommended_scale2=(rec_scale2 if eff_r_sync >= 2 else None),
                    recommended_scale3=(rec_scale3 if eff_r_sync >= 3 else None),
                    recommended_scale4=(rec_scale4 if eff_r_sync >= 4 else None),
                    recommended_scale5=(rec_scale5 if eff_r_sync >= 5 else None),
                    recommended_scale6=(rec_scale6 if eff_r_sync >= 6 else None),
                )
                _say("[calib] branch_writes sweet-spot scale sync: %s -> recommended_scale=%.4g" % (
                    best_cand.get("name", ""), rec_scale))

        smoke_fn = None
        if not args.skip_smoke and args.engine and args.pack and tokenizer is not None and not screened_smoke_ok:
            prompt_ids = render_prompt_ids(tokenizer, template, SMOKE_PROMPT)
            r = res["range"]
            smoke_fn = lambda part: smoke_generate(args.engine, args.pack, part, r["L_start"], r["L_end"],  # noqa: E731
                                                   prompt_ids, decode, args.extra_arg, args.engram,
                                                   max_new=args.smoke_max_new,
                                                   model_family=(family if family != "auto" else None))
        extra_commit_kw = {}
        if dual or use_cross_svd or use_per_block_v4:
            eff_r = int(res.get("rank", 1))
            extra_commit_kw.update({
                "directions2": res.get("directions2") or None,
                "directions3": res.get("directions3") or None,
                "directions4": res.get("directions4") or None,
                "directions5": res.get("directions5") or None,
                "directions6": res.get("directions6") or None,
                "rank": eff_r,
                "recommended_scale2": rec_scale2 if eff_r >= 2 else None,
                "scale2_ratio": scale2_ratio if eff_r >= 2 else None,
                "recommended_scale3": rec_scale3 if eff_r >= 3 else None,
                "scale3_ratio": scale3_ratio if eff_r >= 3 else None,
                "recommended_scale4": rec_scale4 if eff_r >= 4 else None,
                "scale4_ratio": scale4_ratio if eff_r >= 4 else None,
                "recommended_scale5": rec_scale5 if eff_r >= 5 else None,
                "scale5_ratio": scale5_ratio if eff_r >= 5 else None,
                "recommended_scale6": rec_scale6 if eff_r >= 6 else None,
                "scale6_ratio": scale6_ratio if eff_r >= 6 else None,
                "basis_type": res.get("basis_type"),
            })
        if bw_apply_target:
            extra_commit_kw.update({
                "apply_target": bw_apply_target,
                "s_mixer": bw_s_mixer,
                "s_ffn": bw_s_ffn,
            })
        rep = commit_with_selfcheck(out_path, res["directions"], res["layers"], res["range"], n_layers=res["n_layers"],
                                    n_embd=res["n_embd"], model_hint=hint, preset=args.preset,
                                    min_quality=args.min_quality, smoke_fn=smoke_fn, method=eff_method,
                                    recommended_scale=rec_scale, **extra_commit_kw)
        summary["selfcheck"] = rep
        summary["ok"] = rep["ok"]
        summary["error"] = rep["error"]
        rc = 0 if rep["ok"] else 3
        _say("[calib done] %s range=%s..%s layers=%d rank=%d" % ("OK" if rep["ok"] else "FAILED: " + rep["error"],
             res["range"]["L_start"], res["range"]["L_end"], len(res["directions"]), summary.get("rank", 1)))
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
