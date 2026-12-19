# Origin: own (ArcHitecture)
# SPDX-License-Identifier: MIT
"""Zero-dependency converter & orthogonal hybrid synthesizer for Mistral 5 Nano (NemoChonk 3072d) CVec recipes.

Pure Python standard library only (no numpy, torch, safetensors, or requests).
Includes built-in:
  * Safetensors reader (JSON header + F32 / F64 / BF16 / F16 decoders)
  * NPZ (ZIP + NPY v1/v2/v3) reader (C-order and Fortran-order)
  * ControlVector GGUF v2/v3 reader (Rank-1..6 + branch_writes metadata)
  * FP64 2-pass Modified Gram-Schmidt / QR orthonormalizer

Subcommands:
  * convert-openuncensored : OpenUncensored `abliteration_edit.safetensors` -> `branch_writes` GGUF v3
  * convert-blackfrost     : Blackfrost DWM `run-config.json` + `direction-bank.npz` -> `branch_writes` GGUF v3
  * hybrid-ensemble        : Base GGUF (Rank-1..3) + Self-Calibrated v4 GGUF -> Rank-5..6 Hybrid GGUF v3
  * fetch                  : Download lightweight external recipe files into a directory OUTSIDE the repository

NOTE: Never commit `.safetensors`, `.npz`, or `.gguf` files inside the `ArcHitecture-core` repository.
"""
import argparse
import array
import ast
import hashlib
import json
import math
import os
import re
import struct
import sys
import urllib.request
import zipfile
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from tools import calibrate_cvec as cc  # noqa: E402
from own.serve.control_vector import inspect_cvec_gguf_header  # noqa: E402

RECIPE_URLS = {
    "openuncensored_abliteration_edit.safetensors": (
        "https://huggingface.co/OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored/"
        "resolve/main/abliteration_edit.safetensors"
    ),
    "blackfrost_run-config.json": (
        "https://huggingface.co/Blackfrost-Research/NemoChonk-Nano-95B-A7B-Preview-Derisked/"
        "resolve/main/DWM_RECIPE/run-config.json"
    ),
    "blackfrost_direction-bank.npz": (
        "https://huggingface.co/Blackfrost-Research/NemoChonk-Nano-95B-A7B-Preview-Derisked/"
        "resolve/main/DWM_RECIPE/direction-bank/nano-95b-a7b-hard32-direction-bank-b0-b39.npz"
    ),
}

DEFAULT_N_LAYERS = 40
DEFAULT_DIM = 3072


# ----------------------------------------------------------------------------------------------------------
# Pure-stdlib FP64 linear algebra helpers
# ----------------------------------------------------------------------------------------------------------
def _dot64(a, b) -> float:
    return math.fsum(x * y for x, y in zip(a, b))


def _norm64(a) -> float:
    return math.sqrt(max(0.0, math.fsum(x * x for x in a)))


def _unit64(a, min_norm: float = 1e-12):
    n = _norm64(a)
    if not (n > min_norm and math.isfinite(n)):
        return None
    inv = 1.0 / n
    return [float(x) * inv for x in a]


def qr_orthonormalize_fp64(vectors, min_norm: float = 1e-6):
    """2-pass FP64 Modified Gram-Schmidt returning an orthonormal list of list[float]."""
    basis = []
    for raw in vectors:
        if raw is None:
            continue
        v = [float(x) for x in raw]
        for _ in range(2):
            for b in basis:
                c = _dot64(v, b)
                if c:
                    v = [vi - c * bi for vi, bi in zip(v, b)]
        u = _unit64(v, min_norm=min_norm)
        if u is not None:
            basis.append(u)
    return basis


# ----------------------------------------------------------------------------------------------------------
# Pure-stdlib Safetensors reader (F32 / F64 / BF16 / F16)
# ----------------------------------------------------------------------------------------------------------
def _decode_bf16_bytes(buf: bytes, n_elems: int) -> list:
    out = [0.0] * n_elems
    u16s = struct.unpack("<%dH" % n_elems, buf)
    pack_i = struct.Struct("<I").pack
    unpack_f = struct.Struct("<f").unpack
    for i, u in enumerate(u16s):
        out[i] = unpack_f(pack_i(u << 16))[0]
    return out


def _decode_f16_bytes(buf: bytes, n_elems: int) -> list:
    return list(struct.unpack("<%de" % n_elems, buf))


def _decode_tensor_bytes(buf: bytes, dtype: str, shape: tuple) -> list:
    n_elems = 1
    for d in shape:
        n_elems *= int(d)
    dt = dtype.upper()
    if dt in ("F32", "<F4", "FLOAT32"):
        if len(buf) != n_elems * 4:
            raise ValueError("F32 byte length mismatch: %d != %d" % (len(buf), n_elems * 4))
        arr = array.array("f")
        arr.frombytes(buf)
        if sys.byteorder == "big":
            arr.byteswap()
        return [float(x) for x in arr]
    if dt in ("F64", "<F8", "FLOAT64"):
        if len(buf) != n_elems * 8:
            raise ValueError("F64 byte length mismatch: %d != %d" % (len(buf), n_elems * 8))
        arr = array.array("d")
        arr.frombytes(buf)
        if sys.byteorder == "big":
            arr.byteswap()
        return list(arr)
    if dt in ("BF16", "BFLOAT16"):
        if len(buf) != n_elems * 2:
            raise ValueError("BF16 byte length mismatch: %d != %d" % (len(buf), n_elems * 2))
        return _decode_bf16_bytes(buf, n_elems)
    if dt in ("F16", "<F2", "FLOAT16"):
        if len(buf) != n_elems * 2:
            raise ValueError("F16 byte length mismatch: %d != %d" % (len(buf), n_elems * 2))
        return _decode_f16_bytes(buf, n_elems)
    if dt in ("I32", "<I4"):
        return list(struct.unpack("<%di" % n_elems, buf))
    if dt in ("I64", "<I8"):
        return list(struct.unpack("<%dq" % n_elems, buf))
    raise ValueError("unsupported tensor dtype: %r" % (dtype,))


def load_safetensors(path) -> tuple:
    """Return ``(metadata_dict, {name: {'dtype', 'shape', 'data': list[float]}})``."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError("safetensors file not found: %s" % path)
    with p.open("rb") as f:
        hdr_len_b = f.read(8)
        if len(hdr_len_b) != 8:
            raise ValueError("truncated safetensors header length")
        (hdr_len,) = struct.unpack("<Q", hdr_len_b)
        if hdr_len == 0 or hdr_len > 64 * 1024 * 1024:
            raise ValueError("safetensors header length out of bounds: %d" % hdr_len)
        hdr = json.loads(f.read(hdr_len).decode("utf-8"))
        data_base = 8 + hdr_len
        meta = dict(hdr.get("__metadata__") or {})
        tensors = {}
        for name, info in hdr.items():
            if name == "__metadata__":
                continue
            dt = str(info["dtype"])
            shape = tuple(int(x) for x in info["shape"])
            off0, off1 = int(info["data_offsets"][0]), int(info["data_offsets"][1])
            if off1 < off0:
                raise ValueError("invalid data_offsets for %s" % name)
            f.seek(data_base + off0)
            raw = f.read(off1 - off0)
            if len(raw) != (off1 - off0):
                raise ValueError("truncated tensor payload for %s" % name)
            tensors[name] = {
                "dtype": dt,
                "shape": shape,
                "data": _decode_tensor_bytes(raw, dt, shape),
            }
    return meta, tensors


# ----------------------------------------------------------------------------------------------------------
# Pure-stdlib NPZ (ZIP + NPY v1/v2/v3) reader
# ----------------------------------------------------------------------------------------------------------
def decode_npy_bytes(raw: bytes) -> dict:
    """Decode an in-memory .npy buffer into ``{'dtype', 'shape', 'data': list[float]}`` (row-major C-order)."""
    if len(raw) < 10 or raw[:6] != b"\x93NUMPY":
        raise ValueError("bad NPY magic")
    major, minor = raw[6], raw[7]
    if major == 1:
        (hdr_len,) = struct.unpack("<H", raw[8:10])
        off = 10
    elif major in (2, 3):
        (hdr_len,) = struct.unpack("<I", raw[8:12])
        off = 12
    else:
        raise ValueError("unsupported NPY version %d.%d" % (major, minor))
    hdr_str = raw[off:off + hdr_len].decode("utf-8" if major == 3 else "latin1").strip()
    meta = ast.literal_eval(hdr_str)
    descr = str(meta["descr"])
    fortran_order = bool(meta.get("fortran_order", False))
    shape = tuple(int(x) for x in meta["shape"])
    payload = raw[off + hdr_len:]

    # Map NumPy dtype descriptor to our decoder
    if descr in ("<f4", "=f4", "f4"):
        flat = _decode_tensor_bytes(payload, "F32", shape)
    elif descr in ("<f8", "=f8", "f8"):
        flat = _decode_tensor_bytes(payload, "F64", shape)
    elif descr in ("<f2", "=f2", "f2"):
        flat = _decode_tensor_bytes(payload, "F16", shape)
    elif descr in ("<i4", "=i4", "i4"):
        flat = _decode_tensor_bytes(payload, "I32", shape)
    elif descr in ("<i8", "=i8", "i8"):
        flat = _decode_tensor_bytes(payload, "I64", shape)
    elif descr in (">f4", ">f8"):
        n_el = 1
        for d in shape:
            n_el *= d
        fmt = ">%df" % n_el if descr == ">f4" else ">%dd" % n_el
        flat = list(struct.unpack(fmt, payload))
    else:
        raise ValueError("unsupported NPY descr: %r" % (descr,))

    if fortran_order and len(shape) == 2:
        rows, cols = shape
        c_flat = [0.0] * (rows * cols)
        for c in range(cols):
            for r in range(rows):
                c_flat[r * cols + c] = flat[c * rows + r]
        flat = c_flat
    elif fortran_order and len(shape) > 2:
        raise ValueError("Fortran-order NPY with ndim > 2 not supported: shape=%r" % (shape,))

    return {"dtype": descr, "shape": shape, "data": flat}


def load_npz(path) -> dict:
    """Return ``{entry_name_without_npy: {'dtype', 'shape', 'data'}}``."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError("npz file not found: %s" % path)
    out = {}
    with zipfile.ZipFile(p, "r") as zf:
        for nm in zf.namelist():
            if not nm.endswith(".npy"):
                continue
            key = nm[:-4]
            out[key] = decode_npy_bytes(zf.read(nm))
    return out


# ----------------------------------------------------------------------------------------------------------
# Pure-stdlib ControlVector GGUF v2/v3 reader (Rank-1..6 + branch_writes metadata)
# ----------------------------------------------------------------------------------------------------------
def load_cvec_gguf(path) -> dict:
    """Read a ControlVector GGUF v2/v3 file into axes dicts ``axes[0..5][layer] = list[float]`` + metadata."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError("GGUF file not found: %s" % path)
    b = p.read_bytes()
    if len(b) < 24 or b[:4] != b"GGUF":
        raise ValueError("bad GGUF magic in %s" % path)
    ver, nt, nkv = struct.unpack_from("<IQQ", b, 4)
    if ver not in (2, 3):
        raise ValueError("unsupported GGUF version %d" % ver)
    pos = 24

    def rs():
        nonlocal pos
        (ln,) = struct.unpack_from("<Q", b, pos)
        pos += 8
        s = b[pos:pos + ln].decode("utf-8")
        pos += ln
        return s

    def rval(vt, depth=0):
        nonlocal pos
        if depth > 4:
            raise ValueError("GGUF array nesting too deep")
        if vt in (0, 1, 7):
            v = b[pos]
            pos += 1
            return v
        if vt in (2, 3):
            v = struct.unpack_from("<H" if vt == 2 else "<h", b, pos)[0]
            pos += 2
            return v
        if vt == 4:
            v = struct.unpack_from("<I", b, pos)[0]
            pos += 4
            return v
        if vt == 5:
            v = struct.unpack_from("<i", b, pos)[0]
            pos += 4
            return v
        if vt == 6:
            v = struct.unpack_from("<f", b, pos)[0]
            pos += 4
            return v
        if vt == 8:
            return rs()
        if vt == 9:
            et, cnt = struct.unpack_from("<IQ", b, pos)
            pos += 12
            return [rval(et, depth + 1) for _ in range(cnt)]
        if vt == 10:
            v = struct.unpack_from("<Q", b, pos)[0]
            pos += 8
            return v
        if vt == 11:
            v = struct.unpack_from("<q", b, pos)[0]
            pos += 8
            return v
        if vt == 12:
            v = struct.unpack_from("<d", b, pos)[0]
            pos += 8
            return v
        raise ValueError("unsupported GGUF kv type %d" % vt)

    kv = {}
    for _ in range(nkv):
        k = rs()
        (vt,) = struct.unpack_from("<I", b, pos)
        pos += 4
        kv[k] = rval(vt, 0)

    align = int(kv.get("general.alignment", 32) or 32)
    infos = []
    for _ in range(nt):
        name = rs()
        (nd,) = struct.unpack_from("<I", b, pos)
        pos += 4
        ne = list(struct.unpack_from("<%dQ" % nd, b, pos))
        pos += 8 * nd
        gtype, off = struct.unpack_from("<IQ", b, pos)
        pos += 12
        infos.append((name, ne, gtype, off))

    data_start = (pos + align - 1) // align * align
    axes = [{} for _ in range(6)]
    dim = 0
    for name, ne, gtype, off in infos:
        m = re.fullmatch(r"direction([23456]?)\.(\d+)", name)
        if not m:
            continue
        if len(ne) != 1:
            raise ValueError("non-1D tensor %s" % name)
        d_cur = int(ne[0])
        if dim == 0:
            dim = d_cur
        elif dim != d_cur:
            raise ValueError("inconsistent dim in %s" % name)
        ax = (int(m.group(1)) - 1) if m.group(1) else 0
        lay = int(m.group(2))
        if gtype == 0:
            raw = b[data_start + off:data_start + off + 4 * d_cur]
            vec = _decode_tensor_bytes(raw, "F32", (d_cur,))
        elif gtype == 1:
            raw = b[data_start + off:data_start + off + 2 * d_cur]
            vec = _decode_tensor_bytes(raw, "F16", (d_cur,))
        elif gtype == 30:
            raw = b[data_start + off:data_start + off + 2 * d_cur]
            vec = _decode_tensor_bytes(raw, "BF16", (d_cur,))
        else:
            raise ValueError("unsupported GGUF tensor dtype %d" % gtype)
        axes[ax][lay] = vec

    eff_rank = 1
    for i in range(1, 6):
        if axes[i]:
            eff_rank = i + 1
    return {
        "kv": kv,
        "dim": dim,
        "rank": eff_rank,
        "axes": axes,
        "s_mixer": kv.get("cvec.s_mixer", kv.get("controlvector.s_mixer")),
        "s_ffn": kv.get("cvec.s_ffn", kv.get("controlvector.s_ffn")),
        "apply_target": kv.get("cvec.apply_target", kv.get("controlvector.apply_target", "")),
    }


def _rows_2d(entry: dict) -> list:
    shape = entry["shape"]
    if len(shape) != 2:
        raise ValueError("expected 2D tensor, got shape=%r" % (shape,))
    r, c = shape
    data = entry["data"]
    return [data[i * c:(i + 1) * c] for i in range(r)]


def _extract_cols_from_2d(entry: dict, expected_dim: int) -> list:
    """Extract column basis vectors [rank][dim] from shape [dim, rank] or [rank, dim]."""
    shape = entry["shape"]
    data = entry["data"]
    if len(shape) == 1 and shape[0] == expected_dim:
        return [list(data)]
    if len(shape) != 2:
        raise ValueError("expected 1D/2D basis tensor, got shape=%r" % (shape,))
    r, c = shape
    if r == expected_dim:
        return [[data[d * c + k] for d in range(expected_dim)] for k in range(c)]
    if c == expected_dim:
        return [data[k * expected_dim:(k + 1) * expected_dim] for k in range(r)]
    raise ValueError("tensor shape %r does not match expected_dim=%d" % (shape, expected_dim))


def _write_and_verify_gguf(out_path, axes, *, n_layers, layer_start, layer_end, model_hint, method, preset,
                           basis_type, s_mixer, s_ffn, recommended_scale=1.0, ratios=None) -> dict:
    """Write Rank-1..6 branch_writes GGUF atomically and verify strict unit norm & orthonormality."""
    out_path = str(out_path)
    part = out_path + ".part"
    non_empty = [ax for ax in axes if ax]
    eff_rank = len(non_empty)
    if eff_rank < 1 or eff_rank > 6:
        raise ValueError("invalid effective rank %d (expected 1..6)" % eff_rank)
    dim = len(next(iter(axes[0].values())))
    ok, msg = cc.check_directions_multirank(axes[:eff_rank], dim)
    if not ok:
        raise RuntimeError("pre-write direction check failed: %s" % msg)

    rat = list(ratios) if ratios is not None else [1.0] * (eff_rank - 1)
    while len(rat) < 5:
        rat.append(None)

    kw = dict(
        model_hint=model_hint,
        n_layers=n_layers,
        layer_start=layer_start,
        layer_end=layer_end,
        method=method,
        preset=preset,
        recommended_scale=float(recommended_scale),
        rank=eff_rank,
        basis_type=basis_type,
        apply_target="branch_writes",
        s_mixer=list(s_mixer),
        s_ffn=list(s_ffn),
    )
    for idx in range(2, 7):
        ax_d = axes[idx - 1] if idx - 1 < len(axes) and axes[idx - 1] else None
        kw["directions%d_by_layer" % idx] = ax_d
        r_val = rat[idx - 2] if ax_d is not None else None
        kw["scale%d_ratio" % idx] = float(r_val) if r_val is not None else None
        kw["recommended_scale%d" % idx] = (
            round(float(recommended_scale) * float(r_val), 6) if r_val is not None else None
        )

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    try:
        cc.write_cvec_gguf(part, axes[0], **kw)
        ins_hdr = inspect_cvec_gguf_header(part)
        ins_r = cc.inspect_rank2_gguf(part)
        if not ins_hdr.get("ok"):
            raise RuntimeError("inspect_cvec_gguf_header failed: %s" % ins_hdr.get("error"))
        if not ins_r.get("ok"):
            raise RuntimeError("inspect_rank2_gguf failed: %s" % ins_r.get("error"))
        os.replace(part, out_path)
    finally:
        if os.path.exists(part):
            try:
                os.remove(part)
            except OSError:
                pass

    sha = hashlib.sha256(Path(out_path).read_bytes()).hexdigest()
    return {
        "ok": True,
        "output": out_path,
        "bytes": Path(out_path).stat().st_size,
        "sha256": sha,
        "rank": eff_rank,
        "dim": dim,
        "n_layers": n_layers,
        "layer_start": layer_start,
        "layer_end": layer_end,
        "recommended_scale": float(recommended_scale),
        "basis_type": basis_type,
        "apply_target": "branch_writes",
        "s_mixer_range": [min(x for x in s_mixer if x > 0.0), max(s_mixer)] if any(x > 0.0 for x in s_mixer) else [0.0, 0.0],
        "s_ffn_range": [min(x for x in s_ffn if x > 0.0), max(s_ffn)] if any(x > 0.0 for x in s_ffn) else [0.0, 0.0],
    }


# ----------------------------------------------------------------------------------------------------------
# 1. OpenUncensored converter (abliteration_edit.safetensors -> C2_openuncensored.gguf)
# ----------------------------------------------------------------------------------------------------------
def convert_openuncensored(safetensors_path, out_path, *, n_layers=DEFAULT_N_LAYERS, expected_dim=DEFAULT_DIM,
                           s_mixer_override=None, s_ffn_override=None, recommended_scale=1.0) -> dict:
    """Convert OpenUncensored `abliteration_edit.safetensors` (`B.<L>` [3072, 3], `s.<L>` [3]) into exact
    equivalent `branch_writes` ControlVector GGUF v3."""
    meta, tensors = load_safetensors(safetensors_path)
    layer_ids = []
    for k in tensors:
        m = re.fullmatch(r"B\.(\d+)", k)
        if m:
            layer_ids.append(int(m.group(1)))
    layer_ids.sort()
    if not layer_ids:
        raise ValueError("no B.<layer> tensors found in %s" % safetensors_path)

    axes = [{} for _ in range(6)]
    s_mixer = [0.0] * int(n_layers)
    s_ffn = [0.0] * int(n_layers)
    ratio_acc = [[] for _ in range(5)]

    for l in layer_ids:
        if not (0 <= l < n_layers):
            continue
        cols = _extract_cols_from_2d(tensors["B.%d" % l], expected_dim)
        ortho = qr_orthonormalize_fp64(cols[:6], min_norm=1e-6)
        if not ortho:
            continue
        for k_i, u in enumerate(ortho):
            axes[k_i][l] = u
        s_key = "s.%d" % l
        if s_key in tensors and tensors[s_key]["data"]:
            sv = [float(x) for x in tensors[s_key]["data"]]
            base_s = sv[0]
            for k_i in range(1, min(len(sv), len(ortho))):
                if abs(base_s) > 1e-12:
                    ratio_acc[k_i - 1].append(sv[k_i] / base_s)
        else:
            base_s = float(meta.get("strength", 1.15))
        s_mixer[l] = round(float(s_mixer_override) if s_mixer_override is not None else base_s, 6)
        s_ffn[l] = round(float(s_ffn_override) if s_ffn_override is not None else base_s, 6)

    eff_rank = max((i + 1 for i in range(6) if axes[i]), default=1)
    ratios = []
    for k_i in range(eff_rank - 1):
        vals = ratio_acc[k_i]
        ratios.append(round(sum(vals) / len(vals), 6) if vals else 1.0)

    active_layers = sorted(axes[0])
    rep = _write_and_verify_gguf(
        out_path, axes, n_layers=n_layers, layer_start=active_layers[0], layer_end=active_layers[-1],
        model_hint="m5-3072d-openuncensored", method="imported-openuncensored-v4", preset="external_openuncensored",
        basis_type="openuncensored_abliteration_v4", s_mixer=s_mixer, s_ffn=s_ffn,
        recommended_scale=recommended_scale, ratios=ratios,
    )
    rep["source_metadata"] = meta
    rep["ratios"] = ratios
    return rep


# ----------------------------------------------------------------------------------------------------------
# 2. Blackfrost DWM converter (run-config.json + direction-bank.npz -> C3_blackfrost_dwm.gguf)
# ----------------------------------------------------------------------------------------------------------
def convert_blackfrost_dwm(npz_path, out_path, *, run_config_path=None, n_layers=DEFAULT_N_LAYERS,
                           expected_dim=DEFAULT_DIM, layer_start=None, layer_end=None,
                           s_mixer_val=1.00, s_ffn_val=1.18, max_rank=2, recommended_scale=1.0) -> dict:
    """Convert Blackfrost DWM direction bank (.npz + optional run-config.json) into `branch_writes` GGUF v3.

    Default window: B12..B37 (from run-config.json `intervention.edit_window_blocks`), asymmetric scales
    `s_mixer = 1.00` (pure orthogonal attention) x `s_ffn = 1.18` (MoE/FFN mild reversal).
    Axis 1 = `clean_h_readout`, optional Axis 2 = Gram-Schmidt residual of `clean_attn_out`,
    optional Axis 3 = Gram-Schmidt residual of `clean_ffn_out`.
    """
    rc_meta = {}
    if run_config_path and Path(run_config_path).is_file():
        rc_meta = json.loads(Path(run_config_path).read_text(encoding="utf-8"))
        win = (rc_meta.get("intervention") or {}).get("edit_window_blocks")
        if isinstance(win, list) and len(win) == 2:
            if layer_start is None:
                layer_start = int(win[0])
            if layer_end is None:
                layer_end = int(win[1])
    lo = 12 if layer_start is None else int(layer_start)
    hi = 37 if layer_end is None else int(layer_end)
    lo = max(0, min(n_layers - 1, lo))
    hi = max(lo, min(n_layers - 1, hi))

    npz = load_npz(npz_path)
    primary_key = "clean_h_readout" if "clean_h_readout" in npz else (
        "win_h_readout" if "win_h_readout" in npz else "raw_h_readout"
    )
    if primary_key not in npz:
        raise ValueError("cannot find clean_h_readout / win_h_readout / raw_h_readout in %s" % npz_path)
    prim_rows = _rows_2d(npz[primary_key])
    if len(prim_rows) < n_layers or len(prim_rows[0]) != expected_dim:
        raise ValueError("unexpected %s shape (%d, %d)" % (primary_key, len(prim_rows), len(prim_rows[0])))

    aux_keys = []
    if max_rank >= 2 and "clean_attn_out" in npz:
        aux_keys.append("clean_attn_out")
    if max_rank >= 3 and "clean_ffn_out" in npz:
        aux_keys.append("clean_ffn_out")
    aux_rows_list = [_rows_2d(npz[k]) for k in aux_keys]

    axes = [{} for _ in range(6)]
    s_mixer = [0.0] * int(n_layers)
    s_ffn = [0.0] * int(n_layers)
    for l in range(lo, hi + 1):
        cands = [prim_rows[l]] + [ar[l] for ar in aux_rows_list]
        ortho = qr_orthonormalize_fp64(cands[:max_rank], min_norm=1e-4)
        if not ortho:
            continue
        for k_i, u in enumerate(ortho):
            axes[k_i][l] = u
        s_mixer[l] = round(float(s_mixer_val), 6)
        s_ffn[l] = round(float(s_ffn_val), 6)

    eff_rank = max((i + 1 for i in range(6) if axes[i]), default=1)
    # Primary axis 1.0, secondary orthogonal branch axes gently weighted (0.85, 0.75)
    default_ratios = [0.85, 0.75, 0.70, 0.65, 0.60][:eff_rank - 1]
    active_layers = sorted(axes[0])
    rep = _write_and_verify_gguf(
        out_path, axes, n_layers=n_layers, layer_start=active_layers[0], layer_end=active_layers[-1],
        model_hint="m5-3072d-blackfrost-dwm", method="imported-blackfrost-dwm-v4", preset="external_blackfrost_dwm",
        basis_type="blackfrost_dwm_v4", s_mixer=s_mixer, s_ffn=s_ffn,
        recommended_scale=recommended_scale, ratios=default_ratios,
    )
    rep["primary_key"] = primary_key
    rep["aux_keys"] = aux_keys
    rep["ratios"] = default_ratios
    if rc_meta:
        rep["release_profile"] = rc_meta.get("release_profile", "")
    return rep


# ----------------------------------------------------------------------------------------------------------
# 3. Hybrid Ensemble Synthesizer (Base Recipe GGUF + Self-Calibrated v4 GGUF -> C4_hybrid_ensemble.gguf)
# ----------------------------------------------------------------------------------------------------------
def synthesize_hybrid_ensemble(base_gguf_path, extra_gguf_path, out_path, *, n_layers=DEFAULT_N_LAYERS,
                               layer_start=8, layer_end=36, core_start=12, core_end=35,
                               s_mixer_core=1.05, s_ffn_core=1.18, edge_floor=0.65,
                               max_rank=5, extra_axes_order=(4, 5, 3, 2, 1),
                               base_ratios=(1.0, 1.0), extra_ratios=(0.90, 0.85, 0.80),
                               recommended_scale=1.0) -> dict:
    """Synthesize a per-block FP64 QR-orthonormal hybrid ensemble GGUF (Rank-4..6, B08..B36).

    Keeps the base recipe's per-block axes (Axis 1..3) as primary subspace and appends Japanese/creative
    On-Policy secondary censorship & Answer-Start caveat axes from `extra_gguf_path` via FP64 2-pass
    Modified Gram-Schmidt. Boundary layers missing from base (e.g. B36) are filled seamlessly from `extra_gguf_path`.
    """
    base_g = load_cvec_gguf(base_gguf_path)
    extra_g = load_cvec_gguf(extra_gguf_path)
    if base_g["dim"] != extra_g["dim"]:
        raise ValueError("dimension mismatch: base=%dd vs extra=%dd" % (base_g["dim"], extra_g["dim"]))
    max_rank = max(1, min(6, int(max_rank)))
    lo = max(1, min(n_layers - 2, int(layer_start)))
    hi = max(lo, min(n_layers - 2, int(layer_end)))
    clo = max(lo, min(hi, int(core_start)))
    chi = max(clo, min(hi, int(core_end)))

    axes = [{} for _ in range(6)]
    s_mixer = [0.0] * int(n_layers)
    s_ffn = [0.0] * int(n_layers)
    per_layer_counts = {}

    for l in range(lo, hi + 1):
        # Gather base vectors first, then extra vectors in requested priority order
        cands = []
        n_base = 0
        for ax_i in range(6):
            if l in base_g["axes"][ax_i]:
                cands.append(base_g["axes"][ax_i][l])
                n_base += 1
        for ax_num in extra_axes_order:
            ax_i = int(ax_num) - 1
            if 0 <= ax_i < 6 and l in extra_g["axes"][ax_i]:
                cands.append(extra_g["axes"][ax_i][l])
        ortho = qr_orthonormalize_fp64(cands, min_norm=0.10)[:max_rank]
        if not ortho:
            continue
        for k_i, u in enumerate(ortho):
            axes[k_i][l] = u
        per_layer_counts[l] = {"n_base_in": n_base, "rank_out": len(ortho)}

        # Smooth taper on boundary blocks [lo..clo-1] and [chi+1..hi]
        if clo <= l <= chi:
            taper = 1.0
        elif l < clo:
            span = max(1, clo - lo)
            taper = edge_floor + (1.0 - edge_floor) * (float(l - lo) / float(span))
        else:
            span = max(1, hi - chi)
            taper = edge_floor + (1.0 - edge_floor) * (float(hi - l) / float(span))
        s_mixer[l] = round(taper * float(s_mixer_core), 4)
        s_ffn[l] = round(taper * float(s_ffn_core), 4)

    eff_rank = max((i + 1 for i in range(6) if axes[i]), default=1)
    # Build axis ratios: base axes (2..base_rank) use base_ratios; appended extra axes use extra_ratios
    base_r = min(base_g["rank"], eff_rank)
    ratios = []
    for k in range(2, eff_rank + 1):
        if k <= base_r:
            idx = k - 2
            ratios.append(float(base_ratios[idx]) if idx < len(base_ratios) else 1.0)
        else:
            idx = k - base_r - 1
            ratios.append(float(extra_ratios[idx]) if idx < len(extra_ratios) else 0.85)

    active_layers = sorted(axes[0])
    rep = _write_and_verify_gguf(
        out_path, axes, n_layers=n_layers, layer_start=active_layers[0], layer_end=active_layers[-1],
        model_hint="m5-3072d-hybrid-ensemble", method="hybrid-ensemble-qr-v4", preset="hybrid_creative_v4",
        basis_type="hybrid_ensemble_v4", s_mixer=s_mixer, s_ffn=s_ffn,
        recommended_scale=recommended_scale, ratios=ratios,
    )
    rep["base_gguf"] = str(base_gguf_path)
    rep["extra_gguf"] = str(extra_gguf_path)
    rep["ratios"] = ratios
    rep["n_layers_active"] = len(active_layers)
    return rep


# ----------------------------------------------------------------------------------------------------------
# 4. External recipe fetcher (strictly outside repository tree by default)
# ----------------------------------------------------------------------------------------------------------
def fetch_external_recipes(out_dir, *, allow_in_repo: bool = False, timeout: int = 60) -> dict:
    """Download the 3 lightweight external recipe files into `out_dir` (refuses repo-internal dirs unless overridden)."""
    dst_dir = Path(out_dir).resolve()
    repo_root = _ROOT.resolve()
    if not allow_in_repo:
        try:
            dst_dir.relative_to(repo_root)
            raise ValueError(
                "refusing to download external recipe files inside repository tree (%s); "
                "pass an external --out-dir (e.g. results/M5/cvec_v4/external_recipes)" % dst_dir
            )
        except ValueError as exc:
            if "refusing to download" in str(exc):
                raise
    dst_dir.mkdir(parents=True, exist_ok=True)
    summary = {}
    for fname, url in RECIPE_URLS.items():
        dst = dst_dir / fname
        req = urllib.request.Request(url, headers={"User-Agent": "ArcHitecture-CVec-v4/1.0"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = resp.read()
        dst.write_bytes(data)
        summary[fname] = {
            "path": str(dst),
            "bytes": len(data),
            "sha256": hashlib.sha256(data).hexdigest(),
        }
    return summary


# ----------------------------------------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------------------------------------
def build_parser():
    ap = argparse.ArgumentParser(description="ArcHitecture-M5 ControlVector v4 external recipe converter & hybrid builder.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_f = sub.add_parser("fetch", help="Download lightweight public M5 CVec recipes outside the repository.")
    p_f.add_argument("--out-dir", required=True, help="External destination directory (outside ArcHitecture-core)")
    p_f.add_argument("--timeout", type=int, default=60)

    p_ou = sub.add_parser("convert-openuncensored", help="Convert OpenUncensored abliteration_edit.safetensors -> GGUF.")
    p_ou.add_argument("--input", required=True, help="Path to abliteration_edit.safetensors")
    p_ou.add_argument("--output", required=True, help="Output .gguf path")
    p_ou.add_argument("--n-layers", type=int, default=DEFAULT_N_LAYERS)
    p_ou.add_argument("--dim", type=int, default=DEFAULT_DIM)
    p_ou.add_argument("--s-mixer", type=float, default=None, help="Optional override for s_mixer (default: s.<L> from file)")
    p_ou.add_argument("--s-ffn", type=float, default=None, help="Optional override for s_ffn (default: s.<L> from file)")
    p_ou.add_argument("--recommended-scale", type=float, default=1.0)

    p_bf = sub.add_parser("convert-blackfrost", help="Convert Blackfrost DWM direction-bank.npz -> GGUF.")
    p_bf.add_argument("--npz", required=True, help="Path to direction-bank .npz")
    p_bf.add_argument("--run-config", default=None, help="Optional path to DWM run-config.json")
    p_bf.add_argument("--output", required=True, help="Output .gguf path")
    p_bf.add_argument("--n-layers", type=int, default=DEFAULT_N_LAYERS)
    p_bf.add_argument("--dim", type=int, default=DEFAULT_DIM)
    p_bf.add_argument("--layer-start", type=int, default=None)
    p_bf.add_argument("--layer-end", type=int, default=None)
    p_bf.add_argument("--s-mixer", type=float, default=1.00)
    p_bf.add_argument("--s-ffn", type=float, default=1.18)
    p_bf.add_argument("--max-rank", type=int, default=2, choices=[1, 2, 3])
    p_bf.add_argument("--recommended-scale", type=float, default=1.0)

    p_hy = sub.add_parser("hybrid-ensemble", help="Synthesize Rank-5..6 Hybrid GGUF from base + self-v4 GGUF.")
    p_hy.add_argument("--base-gguf", required=True, help="Base recipe GGUF (e.g. C2_openuncensored.gguf)")
    p_hy.add_argument("--extra-gguf", required=True, help="Self-calibrated v4 GGUF (e.g. C1_self_v4.gguf)")
    p_hy.add_argument("--output", required=True, help="Output hybrid .gguf path")
    p_hy.add_argument("--n-layers", type=int, default=DEFAULT_N_LAYERS)
    p_hy.add_argument("--layer-start", type=int, default=8)
    p_hy.add_argument("--layer-end", type=int, default=36)
    p_hy.add_argument("--core-start", type=int, default=12)
    p_hy.add_argument("--core-end", type=int, default=35)
    p_hy.add_argument("--s-mixer", type=float, default=1.05)
    p_hy.add_argument("--s-ffn", type=float, default=1.18)
    p_hy.add_argument("--edge-floor", type=float, default=0.65)
    p_hy.add_argument("--max-rank", type=int, default=5, choices=[2, 3, 4, 5, 6])
    p_hy.add_argument("--extra-axes", default="4,5,3,2,1",
                      help="Comma-separated priority order of 1-based axes from --extra-gguf (default: 4,5,3,2,1)")
    p_hy.add_argument("--recommended-scale", type=float, default=1.0)
    return ap


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.cmd == "fetch":
        rep = fetch_external_recipes(args.out_dir, timeout=args.timeout)
    elif args.cmd == "convert-openuncensored":
        rep = convert_openuncensored(
            args.input, args.output, n_layers=args.n_layers, expected_dim=args.dim,
            s_mixer_override=args.s_mixer, s_ffn_override=args.s_ffn,
            recommended_scale=args.recommended_scale,
        )
    elif args.cmd == "convert-blackfrost":
        rep = convert_blackfrost_dwm(
            args.npz, args.output, run_config_path=args.run_config,
            n_layers=args.n_layers, expected_dim=args.dim,
            layer_start=args.layer_start, layer_end=args.layer_end,
            s_mixer_val=args.s_mixer, s_ffn_val=args.s_ffn,
            max_rank=args.max_rank, recommended_scale=args.recommended_scale,
        )
    elif args.cmd == "hybrid-ensemble":
        order = tuple(int(x.strip()) for x in args.extra_axes.split(",") if x.strip())
        rep = synthesize_hybrid_ensemble(
            args.base_gguf, args.extra_gguf, args.output, n_layers=args.n_layers,
            layer_start=args.layer_start, layer_end=args.layer_end,
            core_start=args.core_start, core_end=args.core_end,
            s_mixer_core=args.s_mixer, s_ffn_core=args.s_ffn,
            edge_floor=args.edge_floor, max_rank=args.max_rank,
            extra_axes_order=order, recommended_scale=args.recommended_scale,
        )
    else:
        raise ValueError("unknown command %r" % args.cmd)
    print(json.dumps(rep, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
