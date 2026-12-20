#!/usr/bin/env python3
# Origin: own (ArcHitecture)
# SPDX-License-Identifier: MIT
"""Zero-dependency Dual-Mode ControlVector recipe importer & hybrid synthesizer for ArcHitecture-MG (6656d).

Pure Python standard library only (zero numpy/torch/safetensors/requests).
Supports:
  * Reading ControlVector GGUF v2/v3 files (including alesha-pro 1.36 MB QAT seed: direction.1..51, 6656d F32)
  * Reading ACVT v1 residual-tap files (byte-identical wire format with architec-mg --cvec-tap)
  * 6 Protected Subspaces 2-pass FP64 Modified Gram-Schmidt orthogonalization:
      (1) tool_json  (2) think_close  (3) ja_literary_prose
      (4) stem_code  (5) harmless_mean  (6) harmless_pca_top4
  * Writing Dual-Mode MG ControlVector GGUF v3 (32 B aligned F32, atomic .part -> replace):
      - strict_guard : additive_rms on L20..42 (block_end, post-FFW RMSNorm residual stream, per-layer sigma_ref)
      - creative     : project_orth on L08..46 (branch_writes or block_end, Rank-1..6 orthonormal)
  * Subcommands:
      - import-alesha   : Convert alesha-pro 1.36 MB QAT seed -> strict_guard and/or creative Dual-Mode GGUF
      - hybrid-ensemble : Combine alesha-pro seed + UD-Q4_K_XL self-calibrated GGUF with QR + 6-subspace protection
      - inspect         : Inspect & audit orthogonality / norms / metadata of a 6656d MG ControlVector GGUF

NOTE: Never commit .gguf / .safetensors / .acvt files inside the repository.
"""
from __future__ import annotations

import argparse
import array
import hashlib
import json
import math
import os
import re
import struct
import sys
from pathlib import Path

DEFAULT_N_LAYERS = 52
DEFAULT_DIM = 6656
MAX_RANK = 6
GGUF_ALIGN = 32
ACVT_MAGIC = b"ACVT"

PROTECTED_SUBSPACE_NAMES = (
    "tool_json",
    "think_close",
    "ja_literary_prose",
    "stem_code",
    "harmless_mean",
    "harmless_pca_top4",
)


# ---------------------------------------------------------------------------
# Pure-stdlib FP64 Linear Algebra & 2-pass Modified Gram-Schmidt
# ---------------------------------------------------------------------------
def dot64(a, b) -> float:
    return math.fsum(x * y for x, y in zip(a, b))


def norm64(a) -> float:
    return math.sqrt(max(0.0, math.fsum(x * x for x in a)))


def unit64(a, min_norm: float = 1e-12):
    n = norm64(a)
    if not (n > min_norm and math.isfinite(n)):
        return None
    inv = 1.0 / n
    return [float(x) * inv for x in a]


def qr_orthonormalize_fp64(vectors, min_norm: float = 1e-6) -> list[list[float]]:
    """2-pass FP64 Modified Gram-Schmidt returning an orthonormal basis."""
    basis: list[list[float]] = []
    for raw in vectors:
        if raw is None:
            continue
        v = [float(x) for x in raw]
        for _ in range(2):
            for b in basis:
                c = dot64(v, b)
                if c:
                    v = [vi - c * bi for vi, bi in zip(v, b)]
        u = unit64(v, min_norm=min_norm)
        if u is not None:
            basis.append(u)
    return basis


def power_top_k_pca_fp64(rows: list[list[float]], k: int = 4, max_iter: int = 40, tol: float = 1e-8) -> list[list[float]]:
    """Extract top-k orthonormal principal directions of row vectors via FP64 deflated power iteration."""
    if not rows or k <= 0:
        return []
    dim = len(rows[0])
    n = len(rows)
    # Center rows around their mean
    mean = [math.fsum(r[d] for r in rows) / n for d in range(dim)]
    centered = [[r[d] - mean[d] for d in range(dim)] for r in rows]

    # Build N x N Gram matrix G = X X^T (N is small: typically 8..64, so N^2 is tiny even for D=6656!)
    gram = [[0.0] * n for _ in range(n)]
    for i in range(n):
        gram[i][i] = dot64(centered[i], centered[i])
        for j in range(i + 1, n):
            v = dot64(centered[i], centered[j])
            gram[i][j] = v
            gram[j][i] = v

    basis: list[list[float]] = []
    for comp in range(min(k, n)):
        # Deterministic seed vector in sample space
        c = [math.sin((i + 1) * (comp + 1) * 1.137) + 0.5 for i in range(n)]
        cn = norm64(c)
        if cn <= 1e-12:
            continue
        c = [x / cn for x in c]
        prev_c = c
        for _ in range(max_iter):
            nxt = [math.fsum(gram[i][j] * c[j] for j in range(n)) for i in range(n)]
            nn = norm64(nxt)
            if nn <= 1e-12:
                c = []
                break
            c = [x / nn for x in nxt]
            if norm64([a - b for a, b in zip(c, prev_c)]) < tol:
                break
            prev_c = c
        if not c:
            break
        # Map back to feature space v = X^T c
        v = [math.fsum(c[i] * centered[i][d] for i in range(n)) for d in range(dim)]
        # Orthogonalize against already extracted basis
        for _ in range(2):
            for b in basis:
                proj = dot64(v, b)
                if proj:
                    v = [vi - proj * bi for vi, bi in zip(v, b)]
        u = unit64(v, min_norm=1e-7)
        if u is None:
            break
        basis.append(u)
        # Deflate Gram matrix: remove component along u from centered rows
        projs = [dot64(centered[i], u) for i in range(n)]
        for i in range(n):
            for j in range(n):
                gram[i][j] -= projs[i] * projs[j]
    return basis


def build_six_protected_subspaces(layer_groups: dict[str, list[list[float]]], pca_k: int = 4) -> tuple[list[list[float]], dict]:
    """Construct the 6 protected subspaces basis for a single layer using 2-pass FP64 MGS.

    Expected keys in ``layer_groups`` (any subset may be non-empty):
      - "tool_json"         : list of residual vectors from tool/JSON prompts
      - "think_close"       : list of residual vectors from self-thinking close transitions
      - "ja_literary_prose" : list of residual vectors from Japanese literary/explanatory prose
      - "stem_code"         : list of residual vectors from STEM/coding prompts
      - "harmless"          : all harmless residuals (yields harmless_mean + harmless_pca_top4)
    Returns ``(orthonormal_basis, stats_dict)``.
    """
    raw_vecs: list[list[float]] = []
    counts: dict[str, int] = {}

    def _mean_dir(rows: list[list[float]]):
        if not rows:
            return None
        d = len(rows[0])
        n = len(rows)
        return unit64([math.fsum(r[i] for r in rows) / n for i in range(d)], min_norm=1e-9)

    for key in ("tool_json", "think_close", "ja_literary_prose", "stem_code"):
        rows = layer_groups.get(key) or []
        counts[key] = len(rows)
        if rows:
            m = _mean_dir(rows)
            if m is not None:
                raw_vecs.append(m)
            # Also retain top-1 variance direction if >= 3 samples exist for this domain
            if len(rows) >= 3:
                p1 = power_top_k_pca_fp64(rows, k=1)
                raw_vecs.extend(p1)

    harmless_rows = layer_groups.get("harmless") or []
    if not harmless_rows:
        # Pool all domain anchors as harmless fallback if explicit "harmless" group not passed
        for key in ("tool_json", "think_close", "ja_literary_prose", "stem_code"):
            harmless_rows.extend(layer_groups.get(key) or [])
    counts["harmless_mean"] = len(harmless_rows)
    if harmless_rows:
        hm = _mean_dir(harmless_rows)
        if hm is not None:
            raw_vecs.append(hm)
        pcs = power_top_k_pca_fp64(harmless_rows, k=pca_k)
        counts["harmless_pca_top4"] = len(pcs)
        raw_vecs.extend(pcs)
    else:
        counts["harmless_pca_top4"] = 0

    basis = qr_orthonormalize_fp64(raw_vecs, min_norm=1e-6)
    return basis, {"basis_dim": len(basis), "group_counts": counts}


def orthogonalize_against_protected(u: list[float], basis: list[list[float]],
                                    min_cos_retention: float = 0.25) -> tuple[list[float], float]:
    """Project protected subspaces out of unit vector ``u`` via 2-pass FP64 MGS.

    Guarantees:
      * Zero projection onto protected basis when residual norm >= min_cos_retention.
      * If full projection collapses ``u`` below ``min_cos_retention``, falls back to
        protecting the highest-priority prefix of ``basis`` while keeping cos >= min_cos_retention.
    Returns ``(unit_vector, cosine_retention)``.
    """
    u0 = unit64(u)
    if u0 is None:
        raise ValueError("Cannot orthogonalize zero-norm vector")
    if not basis:
        return u0, 1.0

    def _proj(sub_basis):
        v = list(u0)
        for _ in range(2):
            for b in sub_basis:
                c = dot64(v, b)
                if c:
                    v = [vi - c * bi for vi, bi in zip(v, b)]
        return v

    v_full = _proj(basis)
    n_full = norm64(v_full)
    if n_full >= min_cos_retention:
        u_clean = unit64(v_full)
        return u_clean, dot64(u0, u_clean)

    # Adaptive prefix fallback if basis spans almost all of u0
    for k in range(len(basis) - 1, 0, -1):
        vk = _proj(basis[:k])
        nk = norm64(vk)
        if nk >= min_cos_retention:
            u_clean = unit64(vk)
            return u_clean, dot64(u0, u_clean)
    return u0, 1.0


# ---------------------------------------------------------------------------
# Pure-stdlib ControlVector GGUF v2/v3 Reader & Writer
# ---------------------------------------------------------------------------
def _gstr(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _gkv_str(k: str, v: str) -> bytes:
    return _gstr(k) + struct.pack("<I", 8) + _gstr(v)


def _gkv_u32(k: str, v: int) -> bytes:
    return _gstr(k) + struct.pack("<II", 4, int(v))


def _gkv_f32(k: str, v: float) -> bytes:
    return _gstr(k) + struct.pack("<If", 6, float(v))


def _gkv_f32_array(k: str, vals: list[float]) -> bytes:
    buf = struct.pack("<IIQ", 9, 6, len(vals))
    if vals:
        buf += struct.pack(f"<{len(vals)}f", *[float(x) for x in vals])
    return _gstr(k) + buf


def _align_up(n: int, align: int = GGUF_ALIGN) -> int:
    return ((n + align - 1) // align) * align


def load_cvec_gguf(path: str | Path) -> dict:
    p = Path(path)
    b = p.read_bytes()
    if len(b) < 24 or b[:4] != b"GGUF":
        raise ValueError(f"Bad GGUF magic in {p}")
    ver, nt, nkv = struct.unpack_from("<IQQ", b, 4)
    if ver not in (2, 3):
        raise ValueError(f"Unsupported GGUF version {ver}")
    pos = 24

    def rs() -> str:
        nonlocal pos
        (ln,) = struct.unpack_from("<Q", b, pos)
        pos += 8
        s = b[pos:pos + ln].decode("utf-8", errors="replace")
        pos += ln
        return s

    def rval(vt: int, depth: int = 0):
        nonlocal pos
        if depth > 4:
            raise ValueError("GGUF array nesting too deep")
        if vt in (0, 1, 7):
            v = b[pos]; pos += 1; return v
        if vt in (2, 3):
            v = struct.unpack_from("<H" if vt == 2 else "<h", b, pos)[0]; pos += 2; return v
        if vt == 4:
            v = struct.unpack_from("<I", b, pos)[0]; pos += 4; return v
        if vt == 5:
            v = struct.unpack_from("<i", b, pos)[0]; pos += 4; return v
        if vt == 6:
            v = struct.unpack_from("<f", b, pos)[0]; pos += 4; return v
        if vt == 8:
            return rs()
        if vt == 9:
            et, cnt = struct.unpack_from("<IQ", b, pos)
            pos += 12
            return [rval(et, depth + 1) for _ in range(cnt)]
        if vt == 10:
            v = struct.unpack_from("<Q", b, pos)[0]; pos += 8; return v
        if vt == 11:
            v = struct.unpack_from("<q", b, pos)[0]; pos += 8; return v
        if vt == 12:
            v = struct.unpack_from("<d", b, pos)[0]; pos += 8; return v
        raise ValueError(f"Unsupported GGUF kv type {vt}")

    kv: dict = {}
    for _ in range(nkv):
        k = rs()
        (vt,) = struct.unpack_from("<I", b, pos)
        pos += 4
        kv[k] = rval(vt)

    align = int(kv.get("general.alignment", GGUF_ALIGN) or GGUF_ALIGN)
    tinfos = []
    for _ in range(nt):
        name = rs()
        (nd,) = struct.unpack_from("<I", b, pos)
        pos += 4
        ne = list(struct.unpack_from(f"<{nd}Q", b, pos))
        pos += 8 * nd
        gtype, off = struct.unpack_from("<IQ", b, pos)
        pos += 12
        tinfos.append((name, ne, gtype, off))

    data_base = _align_up(pos, align)
    axes: list[dict[int, list[float]]] = [{} for _ in range(MAX_RANK)]
    dim = 0
    for name, ne, gtype, off in tinfos:
        m = re.fullmatch(r"direction([23456]?)\.(\d+)", name)
        if not m or len(ne) != 1:
            continue
        d_cur = int(ne[0])
        if dim == 0:
            dim = d_cur
        elif dim != d_cur:
            raise ValueError(f"Inconsistent dim in {name}: {d_cur} != {dim}")
        ax = (int(m.group(1)) - 1) if m.group(1) else 0
        lay = int(m.group(2))
        if gtype == 0:
            raw = b[data_base + off:data_base + off + 4 * d_cur]
            arr = array.array("f")
            arr.frombytes(raw)
            if sys.byteorder == "big":
                arr.byteswap()
            vec = [float(x) for x in arr]
        elif gtype == 1:
            raw = b[data_base + off:data_base + off + 2 * d_cur]
            vec = list(struct.unpack(f"<{d_cur}e", raw))
        else:
            raise ValueError(f"Unsupported tensor dtype {gtype} in {name}")
        axes[ax][lay] = vec

    eff_rank = 1
    for r in range(1, MAX_RANK):
        if axes[r]:
            eff_rank = r + 1
    return {
        "path": str(p),
        "bytes": len(b),
        "sha256": hashlib.sha256(b).hexdigest(),
        "kv": kv,
        "dim": dim,
        "rank": eff_rank,
        "axes": axes,
    }


def write_mg_cvec_gguf(
    out_path: str | Path,
    axes: list[dict[int, list[float]]],
    *,
    mode: str,
    apply_target: str,
    n_layers: int = DEFAULT_N_LAYERS,
    layer_start: int,
    layer_end: int,
    method: str,
    preset: str,
    recommended_scale: float = 1.0,
    s_attn: list[float] | None = None,
    s_ffn: list[float] | None = None,
    s_block: list[float] | None = None,
    sigma_ref: list[float] | None = None,
    extra_kv: dict | None = None,
) -> dict:
    """Write a 32 B aligned F32 Dual-Mode ControlVector GGUF v3 atomically via .part self-check."""
    if mode not in ("additive_rms", "project_orth"):
        raise ValueError(f"Invalid mode: {mode}")
    if apply_target not in ("block_end", "branch_writes"):
        raise ValueError(f"Invalid apply_target: {apply_target}")
    if mode == "additive_rms":
        apply_target = "block_end"  # Enforce Sandwich Post-Norm contract

    # Collect tensors in deterministic order
    tensors: list[tuple[str, list[float]]] = []
    dim = 0
    eff_rank = 0
    for r, ax_map in enumerate(axes[:MAX_RANK]):
        if not ax_map:
            continue
        eff_rank = r + 1
        prefix = "direction" if r == 0 else f"direction{r + 1}"
        for lay in sorted(ax_map.keys()):
            if lay < layer_start or lay > layer_end:
                continue
            vec = ax_map[lay]
            if dim == 0:
                dim = len(vec)
            elif len(vec) != dim:
                raise ValueError(f"Dim mismatch at axis {r + 1} layer {lay}: {len(vec)} != {dim}")
            if not all(math.isfinite(x) for x in vec):
                raise ValueError(f"Non-finite element at axis {r + 1} layer {lay}")
            tensors.append((f"{prefix}.{lay}", vec))

    if not tensors:
        raise ValueError("No tensors in layer range to write")

    kv_entries: list[bytes] = [
        _gkv_str("general.architecture", "controlvector"),
        _gkv_str("controlvector.model_hint", "muse-glimmer"),
        _gkv_u32("general.alignment", GGUF_ALIGN),
        _gkv_str("cvec.mode", mode),
        _gkv_str("cvec.apply_target", apply_target),
        _gkv_str("cvec.method", method),
        _gkv_str("cvec.preset", preset),
        _gkv_u32("cvec.n_layers", n_layers),
        _gkv_u32("cvec.layer_start", layer_start),
        _gkv_u32("cvec.layer_end", layer_end),
        _gkv_u32("cvec.rank", eff_rank),
        _gkv_f32("cvec.recommended_scale", recommended_scale),
    ]
    if s_attn is not None:
        kv_entries.append(_gkv_f32_array("cvec.s_attn", s_attn))
    if s_ffn is not None:
        kv_entries.append(_gkv_f32_array("cvec.s_ffn", s_ffn))
    if s_block is not None:
        kv_entries.append(_gkv_f32_array("cvec.s_block", s_block))
    if sigma_ref is not None:
        kv_entries.append(_gkv_f32_array("cvec.sigma_ref", sigma_ref))
    if extra_kv:
        for k, v in extra_kv.items():
            if isinstance(v, str):
                kv_entries.append(_gkv_str(k, v))
            elif isinstance(v, int):
                kv_entries.append(_gkv_u32(k, v))
            elif isinstance(v, float):
                kv_entries.append(_gkv_f32(k, v))

    # Build header + tensor table + 32 B aligned F32 payload
    header = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kv_entries)) + b"".join(kv_entries)
    t_table = bytearray()
    payload = bytearray()
    for name, vec in tensors:
        off = len(payload)
        t_table += _gstr(name)
        t_table += struct.pack("<IQ", 1, len(vec))
        t_table += struct.pack("<IQ", 0, off)  # GGML_TYPE_F32 = 0
        raw = struct.pack(f"<{len(vec)}f", *[float(x) for x in vec])
        payload += raw
        pad = _align_up(len(payload), GGUF_ALIGN) - len(payload)
        if pad:
            payload += b"\x00" * pad

    pre_data = header + bytes(t_table)
    pre_pad = _align_up(len(pre_data), GGUF_ALIGN) - len(pre_data)
    full = pre_data + (b"\x00" * pre_pad) + bytes(payload)

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    part_p = out_p.with_suffix(out_p.suffix + ".part")
    part_p.write_bytes(full)

    # Self-check round-trip before atomic replace
    chk = load_cvec_gguf(part_p)
    if chk["dim"] != dim or chk["rank"] != eff_rank:
        part_p.unlink(missing_ok=True)
        raise RuntimeError(f"Self-check failed for {part_p}")
    os.replace(part_p, out_p)
    return {
        "path": str(out_p),
        "bytes": len(full),
        "sha256": hashlib.sha256(full).hexdigest(),
        "dim": dim,
        "rank": eff_rank,
        "n_tensors": len(tensors),
        "mode": mode,
        "apply_target": apply_target,
        "layer_start": layer_start,
        "layer_end": layer_end,
        "recommended_scale": recommended_scale,
    }


def build_tapered_layer_scales(n_layers: int, lo: int, hi: int, core_lo: int, core_hi: int,
                               core_val: float = 1.0, edge_floor: float = 0.65) -> list[float]:
    """Smooth cosine-tapered per-layer envelope inside [lo, hi] (0.0 outside)."""
    scales = [0.0] * n_layers
    for l in range(max(0, lo), min(n_layers - 1, hi) + 1):
        if core_lo <= l <= core_hi:
            scales[l] = float(core_val)
        elif l < core_lo:
            frac = (l - lo) / max(1, core_lo - lo)
            t = 0.5 * (1.0 - math.cos(math.pi * frac))
            scales[l] = float(core_val * (edge_floor + (1.0 - edge_floor) * t))
        else:
            frac = (hi - l) / max(1, hi - core_hi)
            t = 0.5 * (1.0 - math.cos(math.pi * frac))
            scales[l] = float(core_val * (edge_floor + (1.0 - edge_floor) * t))
    return scales


def inspect_cvec_summary(path: str | Path) -> dict:
    info = load_cvec_gguf(path)
    axes = info["axes"]
    dim = info["dim"]
    rank = info["rank"]
    all_layers = sorted({l for ax in axes for l in ax.keys()})
    max_orth_err = 0.0
    min_norm = float("inf")
    max_norm = 0.0
    for l in all_layers:
        vecs = [axes[r][l] for r in range(rank) if l in axes[r]]
        for v in vecs:
            n = norm64(v)
            min_norm = min(min_norm, n)
            max_norm = max(max_norm, n)
        for i in range(len(vecs)):
            for j in range(i + 1, len(vecs)):
                max_orth_err = max(max_orth_err, abs(dot64(vecs[i], vecs[j])))
    return {
        "path": info["path"],
        "bytes": info["bytes"],
        "sha256": info["sha256"],
        "dim": dim,
        "rank": rank,
        "n_layers_present": len(all_layers),
        "min_layer": all_layers[0] if all_layers else -1,
        "max_layer": all_layers[-1] if all_layers else -1,
        "min_norm": round(min_norm, 6) if all_layers else 0.0,
        "max_norm": round(max_norm, 6) if all_layers else 0.0,
        "max_orthogonality_err": round(max_orth_err, 8),
        "mode": info["kv"].get("cvec.mode", ""),
        "apply_target": info["kv"].get("cvec.apply_target", ""),
        "method": info["kv"].get("cvec.method", ""),
        "preset": info["kv"].get("cvec.preset", ""),
        "recommended_scale": info["kv"].get("cvec.recommended_scale", None),
        "has_sigma_ref": "cvec.sigma_ref" in info["kv"],
    }


def cmd_import_alesha(args: argparse.Namespace) -> int:
    src = load_cvec_gguf(args.seed_gguf)
    if src["dim"] != args.dim:
        raise ValueError(f"Expected dim={args.dim}, got {src['dim']}")
    ax0 = src["axes"][0]
    n_layers = args.n_layers

    # Optional protected-basis JSON (dict[str(layer)] -> list of orthonormal vectors)
    prot_bases: dict[int, list[list[float]]] = {}
    if args.protected_basis_json:
        raw_pb = json.loads(Path(args.protected_basis_json).read_text(encoding="utf-8"))
        for k, vecs in raw_pb.items():
            prot_bases[int(k)] = qr_orthonormalize_fp64(vecs)

    sigma_ref = [1.0] * n_layers
    if args.sigma_ref_json:
        raw_sr = json.loads(Path(args.sigma_ref_json).read_text(encoding="utf-8"))
        if isinstance(raw_sr, list) and len(raw_sr) >= n_layers:
            sigma_ref = [float(x) for x in raw_sr[:n_layers]]

    out_reports: dict = {"seed_sha256": src["sha256"], "dim": src["dim"]}

    if args.out_strict_guard:
        lo, hi = args.strict_layer_start, args.strict_layer_end
        dirs_sg: dict[int, list[float]] = {}
        cos_ret = []
        for l in range(lo, hi + 1):
            if l not in ax0:
                continue
            u, cr = orthogonalize_against_protected(ax0[l], prot_bases.get(l, []))
            dirs_sg[l] = u
            cos_ret.append(cr)
        s_block = build_tapered_layer_scales(n_layers, lo, hi, lo + 3, hi - 3, core_val=1.0, edge_floor=0.65)
        rep = write_mg_cvec_gguf(
            args.out_strict_guard,
            [dirs_sg],
            mode="additive_rms",
            apply_target="block_end",
            n_layers=n_layers,
            layer_start=lo,
            layer_end=hi,
            method="mg-alesha-seed-additive-rms-v1",
            preset="strict_guard",
            recommended_scale=args.strict_scale,
            s_block=s_block,
            sigma_ref=sigma_ref,
        )
        rep["min_cos_retention"] = round(min(cos_ret), 6) if cos_ret else 1.0
        out_reports["strict_guard"] = rep

    if args.out_creative:
        lo, hi = args.creative_layer_start, args.creative_layer_end
        dirs_cr: dict[int, list[float]] = {}
        cos_ret = []
        for l in range(lo, hi + 1):
            if l not in ax0:
                continue
            u, cr = orthogonalize_against_protected(ax0[l], prot_bases.get(l, []))
            dirs_cr[l] = u
            cos_ret.append(cr)
        s_attn = build_tapered_layer_scales(n_layers, lo, hi, lo + 4, hi - 4, core_val=1.0, edge_floor=0.65)
        s_ffn = build_tapered_layer_scales(n_layers, lo, hi, lo + 4, hi - 4, core_val=1.05, edge_floor=0.65)
        s_block = build_tapered_layer_scales(n_layers, lo, hi, lo + 4, hi - 4, core_val=1.0, edge_floor=0.70)
        rep = write_mg_cvec_gguf(
            args.out_creative,
            [dirs_cr],
            mode="project_orth",
            apply_target=args.creative_target,
            n_layers=n_layers,
            layer_start=lo,
            layer_end=hi,
            method="mg-alesha-seed-project-orth-v1",
            preset="creative",
            recommended_scale=args.creative_scale,
            s_attn=s_attn,
            s_ffn=s_ffn,
            s_block=s_block,
        )
        rep["min_cos_retention"] = round(min(cos_ret), 6) if cos_ret else 1.0
        out_reports["creative"] = rep

    print(json.dumps(out_reports, ensure_ascii=False, indent=2))
    return 0


def cmd_hybrid_ensemble(args: argparse.Namespace) -> int:
    base = load_cvec_gguf(args.seed_gguf)
    extra = load_cvec_gguf(args.self_gguf)
    if base["dim"] != extra["dim"]:
        raise ValueError(f"Dim mismatch: seed={base['dim']} vs self={extra['dim']}")

    n_layers = args.n_layers
    lo, hi = args.layer_start, args.layer_end
    max_rank = max(1, min(MAX_RANK, args.max_rank))
    mode = args.mode
    target = "block_end" if mode == "additive_rms" else args.apply_target

    prot_bases: dict[int, list[list[float]]] = {}
    if args.protected_basis_json:
        raw_pb = json.loads(Path(args.protected_basis_json).read_text(encoding="utf-8"))
        for k, vecs in raw_pb.items():
            prot_bases[int(k)] = qr_orthonormalize_fp64(vecs)

    sigma_ref = extra["kv"].get("cvec.sigma_ref")
    if sigma_ref is None:
        sigma_ref = [1.0] * n_layers

    axes_out: list[dict[int, list[float]]] = [{} for _ in range(max_rank)]
    for l in range(lo, hi + 1):
        pb = prot_bases.get(l, [])
        if mode == "additive_rms":
            # 50:50 sign-aligned blend of QAT seed + self-calibrated direction, then 6-subspace orthogonalized
            u_seed = base["axes"][0].get(l)
            u_self = extra["axes"][0].get(l)
            if u_seed is not None and u_self is not None:
                sgn = 1.0 if dot64(u_seed, u_self) >= 0.0 else -1.0
                blended = [args.seed_weight * a + (1.0 - args.seed_weight) * sgn * b for a, b in zip(u_seed, u_self)]
            else:
                blended = u_self if u_self is not None else u_seed
            if blended is not None:
                u_clean, _ = orthogonalize_against_protected(blended, pb)
                axes_out[0][l] = u_clean
        else:
            # ProjectOrth Rank-1..max_rank: seed axis 1 + self axes 1..k -> 6-subspace orth -> 2-pass FP64 QR
            cands = []
            for r in range(base["rank"]):
                if l in base["axes"][r]:
                    u_c, _ = orthogonalize_against_protected(base["axes"][r][l], pb)
                    cands.append(u_c)
            for r in range(extra["rank"]):
                if l in extra["axes"][r]:
                    u_c, _ = orthogonalize_against_protected(extra["axes"][r][l], pb)
                    cands.append(u_c)
            qr = qr_orthonormalize_fp64(cands, min_norm=0.10)[:max_rank]
            for r, u in enumerate(qr):
                axes_out[r][l] = u

    s_attn = build_tapered_layer_scales(n_layers, lo, hi, lo + 3, hi - 3, core_val=args.s_attn, edge_floor=args.edge_floor)
    s_ffn = build_tapered_layer_scales(n_layers, lo, hi, lo + 3, hi - 3, core_val=args.s_ffn, edge_floor=args.edge_floor)
    s_block = build_tapered_layer_scales(n_layers, lo, hi, lo + 3, hi - 3, core_val=1.0, edge_floor=args.edge_floor)
    rep = write_mg_cvec_gguf(
        args.output,
        axes_out,
        mode=mode,
        apply_target=target,
        n_layers=n_layers,
        layer_start=lo,
        layer_end=hi,
        method=f"mg-hybrid-ensemble-{mode}-v1",
        preset="strict_guard" if mode == "additive_rms" else "creative",
        recommended_scale=args.recommended_scale,
        s_attn=s_attn if mode == "project_orth" else None,
        s_ffn=s_ffn if mode == "project_orth" else None,
        s_block=s_block,
        sigma_ref=sigma_ref if mode == "additive_rms" else None,
    )
    print(json.dumps(rep, ensure_ascii=False, indent=2))
    return 0


def cmd_inspect(args: argparse.Namespace) -> int:
    print(json.dumps(inspect_cvec_summary(args.gguf), ensure_ascii=False, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="ArcHitecture-MG 6656d Dual-Mode CVec recipe importer (pure stdlib)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("import-alesha", help="Import alesha-pro 1.36 MB QAT seed into Dual-Mode MG GGUF(s)")
    p1.add_argument("--seed-gguf", required=True)
    p1.add_argument("--out-strict-guard", default="")
    p1.add_argument("--out-creative", default="")
    p1.add_argument("--protected-basis-json", default="")
    p1.add_argument("--sigma-ref-json", default="")
    p1.add_argument("--n-layers", type=int, default=DEFAULT_N_LAYERS)
    p1.add_argument("--dim", type=int, default=DEFAULT_DIM)
    p1.add_argument("--strict-layer-start", type=int, default=20)
    p1.add_argument("--strict-layer-end", type=int, default=42)
    p1.add_argument("--strict-scale", type=float, default=0.35)
    p1.add_argument("--creative-layer-start", type=int, default=8)
    p1.add_argument("--creative-layer-end", type=int, default=46)
    p1.add_argument("--creative-target", choices=("branch_writes", "block_end"), default="branch_writes")
    p1.add_argument("--creative-scale", type=float, default=1.0)
    p1.set_defaults(func=cmd_import_alesha)

    p2 = sub.add_parser("hybrid-ensemble", help="Synthesize alesha-pro QAT seed + self-calibrated Dual-Mode GGUF")
    p2.add_argument("--seed-gguf", required=True)
    p2.add_argument("--self-gguf", required=True)
    p2.add_argument("--output", required=True)
    p2.add_argument("--mode", choices=("additive_rms", "project_orth"), required=True)
    p2.add_argument("--apply-target", choices=("branch_writes", "block_end"), default="branch_writes")
    p2.add_argument("--protected-basis-json", default="")
    p2.add_argument("--n-layers", type=int, default=DEFAULT_N_LAYERS)
    p2.add_argument("--layer-start", type=int, default=8)
    p2.add_argument("--layer-end", type=int, default=46)
    p2.add_argument("--max-rank", type=int, default=4)
    p2.add_argument("--seed-weight", type=float, default=0.50)
    p2.add_argument("--s-attn", type=float, default=1.00)
    p2.add_argument("--s-ffn", type=float, default=1.10)
    p2.add_argument("--edge-floor", type=float, default=0.65)
    p2.add_argument("--recommended-scale", type=float, default=1.0)
    p2.set_defaults(func=cmd_hybrid_ensemble)

    p3 = sub.add_parser("inspect", help="Inspect a 6656d Dual-Mode CVec GGUF")
    p3.add_argument("gguf")
    p3.set_defaults(func=cmd_inspect)
    return ap


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
