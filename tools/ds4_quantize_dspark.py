# Origin: own (ArcHitecture)
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
"""Offline DSpark (`dflash` / BACKBONE_DSV41) routed-expert quantizer (Phase XT-4 Step 2).

Converts the 9 large MXFP4 (GGML_TYPE_MXFP4 = 39) routed expert tensors in a DSpark GGUF v3
(`blk.{0,1,2}.ffn_{gate,up,down}_exps.weight`, ~6.72 GiB) into:
  - `IQ2_XXS` (GGML_TYPE_IQ2_XXS = 16, ~3.26 GiB -> saves ~3.46 GiB VRAM)
  - `IQ1_S`   (GGML_TYPE_IQ1_S   = 19, ~2.47 GiB -> saves ~4.25 GiB VRAM)
  - `IQ2_S`   (GGML_TYPE_IQ2_S   = 22, 2.5625 bpw, 82 B / 256 elems)
while copying ALL remaining 69 sensitive non-expert tensors (Attention, `fc.weight`,
`markov_w1/w2`, `conf_proj`, Shared Expert, mHC, norms, biases; ~0.71 GiB) and every GGUF KV
metadata entry byte-for-byte intact!

Uses the zero-dependency C++20 multi-threaded quantizer `architec-ds4-quant` (pure MIT).
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import shutil
import struct
import subprocess
import sys
import time
from pathlib import Path

GGUF_MAGIC = 0x46554747
GGML_TYPE_MXFP4 = 39
GGML_TYPE_IQ2_XXS = 16
GGML_TYPE_IQ1_S = 19
GGML_TYPE_IQ2_S = 22

_TYPE_GEOM: dict[int, tuple[int, int]] = {
    0: (1, 4),      # F32
    1: (1, 2),      # F16
    2: (32, 18),    # Q4_0
    3: (32, 20),    # Q4_1
    6: (32, 22),    # Q5_0
    7: (32, 24),    # Q5_1
    8: (32, 34),    # Q8_0
    9: (32, 36),    # Q8_1
    10: (256, 84),  # Q2_K
    11: (256, 110), # Q3_K
    12: (256, 144), # Q4_K
    13: (256, 176), # Q5_K
    14: (256, 210), # Q6_K
    15: (256, 292), # Q8_K
    16: (256, 66),  # IQ2_XXS
    17: (256, 74),  # IQ2_XS
    18: (256, 98),  # IQ3_XXS
    19: (256, 50),  # IQ1_S
    20: (32, 18),   # IQ4_NL
    21: (256, 110), # IQ3_S
    22: (256, 82),  # IQ2_S
    23: (256, 136), # IQ4_XS
    29: (256, 56),  # IQ1_M
    30: (1, 2),     # BF16
    39: (32, 17),   # MXFP4
}

_COPY_CHUNK = 16 * 1024 * 1024


def align_up(v: int, a: int) -> int:
    return ((v + a - 1) // a) * a


def set_low_impact_priority() -> None:
    if os.name == "nt":
        try:
            h = ctypes.windll.kernel32.GetCurrentProcess()
            ctypes.windll.kernel32.SetPriorityClass(h, 0x00004000)  # BELOW_NORMAL_PRIORITY_CLASS
        except Exception:
            pass


def tensor_nbytes(ggml_type: int, dims: list[int]) -> int:
    if not dims:
        return 0
    if ggml_type not in _TYPE_GEOM:
        raise ValueError(f"Unsupported GGML type {ggml_type}")
    be, bb = _TYPE_GEOM[ggml_type]
    if dims[0] % be != 0:
        raise ValueError(f"dims[0]={dims[0]} not divisible by {be} for type {ggml_type}")
    rows = 1
    for d in dims[1:]:
        rows *= d
    return rows * (dims[0] // be) * bb


def _read_exact(f, n: int) -> bytes:
    b = f.read(n)
    if len(b) != n:
        raise IOError(f"Unexpected EOF (wanted {n}, got {len(b)})")
    return b


def _read_gguf_str(f) -> str:
    n = struct.unpack("<Q", _read_exact(f, 8))[0]
    return _read_exact(f, n).decode("utf-8")


def _skip_gguf_val(f, vtype: int) -> int | None:
    """Skip a GGUF KV value; returns integer value when vtype is scalar int (for general.alignment)."""
    sz_map = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    fmt_int = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 7: "<B", 10: "<Q", 11: "<q"}
    if vtype in fmt_int:
        return int(struct.unpack(fmt_int[vtype], _read_exact(f, sz_map[vtype]))[0])
    if vtype in sz_map:
        f.seek(sz_map[vtype], os.SEEK_CUR)
        return None
    if vtype == 8:
        _read_gguf_str(f)
        return None
    if vtype == 9:
        et, cnt = struct.unpack("<IQ", _read_exact(f, 12))
        if et in (8, 9):
            for _ in range(cnt):
                _skip_gguf_val(f, et)
        else:
            if et not in sz_map:
                raise ValueError(f"Unknown GGUF array elem type {et}")
            f.seek(cnt * sz_map[et], os.SEEK_CUR)
        return None
    raise ValueError(f"Unknown GGUF KV type {vtype}")


def parse_gguf_raw(path: Path) -> dict:
    """Parse a GGUF v2/v3 file, capturing raw header+KV bytes verbatim for lossless metadata preservation."""
    with path.open("rb") as f:
        magic, ver, n_tensors, n_kv = struct.unpack("<IIQQ", _read_exact(f, 24))
        if magic != GGUF_MAGIC or ver not in (2, 3):
            raise ValueError(f"Invalid GGUF header in {path}: magic=0x{magic:08x} ver={ver}")
        alignment = 32
        kv_start = f.tell()
        for _ in range(n_kv):
            key = _read_gguf_str(f)
            vtype = struct.unpack("<I", _read_exact(f, 4))[0]
            ival = _skip_gguf_val(f, vtype)
            if key == "general.alignment" and ival and ival > 0:
                alignment = int(ival)
        kv_end = f.tell()

        tensors: list[dict] = []
        for _ in range(n_tensors):
            name = _read_gguf_str(f)
            nd = struct.unpack("<I", _read_exact(f, 4))[0]
            dims = list(struct.unpack(f"<{nd}Q", _read_exact(f, 8 * nd)))
            tid, rel_off = struct.unpack("<IQ", _read_exact(f, 12))
            nb = tensor_nbytes(tid, dims)
            tensors.append({
                "name": name,
                "dims": dims,
                "type": tid,
                "offset": rel_off,
                "nbytes": nb,
            })
        header_end = f.tell()
        data_start = align_up(header_end, alignment)
        for t in tensors:
            t["abs_off"] = data_start + t["offset"]

        f.seek(0)
        prefix_bytes = f.read(kv_end)  # magic + ver + n_tensors + n_kv + exact KV table bytes
        assert len(prefix_bytes) == kv_end and kv_start == 24

    return {
        "version": ver,
        "n_tensors": n_tensors,
        "n_kv": n_kv,
        "alignment": alignment,
        "prefix_bytes": prefix_bytes,
        "data_start": data_start,
        "tensors": tensors,
    }


def is_target_routed_expert_tensor(name: str, ggml_type: int) -> bool:
    """Match only DSpark routed expert weights (`blk.*.ffn_{gate,up,down}_exps.weight`) in MXFP4."""
    if ggml_type != GGML_TYPE_MXFP4:
        return False
    return (
        name.startswith("blk.")
        and (
            name.endswith(".ffn_gate_exps.weight")
            or name.endswith(".ffn_up_exps.weight")
            or name.endswith(".ffn_down_exps.weight")
        )
    )


def find_quant_exe(explicit: Path | None = None) -> Path:
    if explicit is not None:
        if not explicit.is_file():
            raise FileNotFoundError(f"Quantizer binary not found: {explicit}")
        return explicit
    root = Path(__file__).resolve().parents[1]
    for sub in ("build", "build_258v", "build-release", "."):
        for nm in ("architec-ds4-quant.exe", "architec-ds4-quant"):
            p = root / sub / nm
            if p.is_file():
                return p
    raise FileNotFoundError(
        "architec-ds4-quant executable not found; pass --quant-exe <path> after building CMake target architec-ds4-quant"
    )


def quantize_dspark_gguf(
    src_gguf: Path,
    dst_gguf: Path,
    *,
    dst_type_name: str = "IQ2_XXS",
    quant_exe: Path | None = None,
    threads: int = 0,
    min_free_gib: float = 20.0,
    low_impact: bool = False,
    verbose: bool = True,
) -> dict:
    if low_impact:
        set_low_impact_priority()

    t_norm = dst_type_name.upper()
    if t_norm == "IQ2_XXS":
        dst_type_id = GGML_TYPE_IQ2_XXS
    elif t_norm == "IQ1_S":
        dst_type_id = GGML_TYPE_IQ1_S
    elif t_norm == "IQ2_S":
        dst_type_id = GGML_TYPE_IQ2_S
    else:
        raise ValueError(f"Unsupported dst_type={dst_type_name!r}; expected IQ2_XXS, IQ1_S or IQ2_S")

    if src_gguf.resolve() == dst_gguf.resolve():
        raise ValueError("dst_gguf must differ from src_gguf (non-destructive rule)")

    qexe = find_quant_exe(quant_exe)
    meta = parse_gguf_raw(src_gguf)
    align = int(meta["alignment"])

    # Plan output tensor layouts & verify free disk space
    out_tensors: list[dict] = []
    cur_rel_off = 0
    n_quantized = 0
    n_copied = 0
    orig_exp_bytes = 0
    new_exp_bytes = 0
    non_exp_bytes = 0

    for t in meta["tensors"]:
        cur_rel_off = align_up(cur_rel_off, align)
        if is_target_routed_expert_tensor(t["name"], t["type"]):
            new_nb = tensor_nbytes(dst_type_id, t["dims"])
            out_t = {
                "name": t["name"],
                "dims": t["dims"],
                "src_type": t["type"],
                "dst_type": dst_type_id,
                "src_abs_off": t["abs_off"],
                "src_nbytes": t["nbytes"],
                "dst_rel_off": cur_rel_off,
                "dst_nbytes": new_nb,
                "action": "quantize",
            }
            n_quantized += 1
            orig_exp_bytes += t["nbytes"]
            new_exp_bytes += new_nb
        else:
            out_t = {
                "name": t["name"],
                "dims": t["dims"],
                "src_type": t["type"],
                "dst_type": t["type"],
                "src_abs_off": t["abs_off"],
                "src_nbytes": t["nbytes"],
                "dst_rel_off": cur_rel_off,
                "dst_nbytes": t["nbytes"],
                "action": "copy",
            }
            n_copied += 1
            non_exp_bytes += t["nbytes"]
        out_tensors.append(out_t)
        cur_rel_off += out_t["dst_nbytes"]

    if n_quantized == 0:
        raise RuntimeError(f"No MXFP4 routed expert tensors found in {src_gguf}")

    # Build new GGUF v3 header (exact KV bytes + updated tensor descriptors)
    hdr = bytearray(meta["prefix_bytes"])
    for ot in out_tensors:
        nb_name = ot["name"].encode("utf-8")
        hdr += struct.pack("<Q", len(nb_name))
        hdr += nb_name
        hdr += struct.pack("<I", len(ot["dims"]))
        for d in ot["dims"]:
            hdr += struct.pack("<Q", d)
        hdr += struct.pack("<IQ", ot["dst_type"], ot["dst_rel_off"])

    dst_data_start = align_up(len(hdr), align)
    hdr += b"\x00" * (dst_data_start - len(hdr))
    total_out_bytes = dst_data_start + align_up(cur_rel_off, align)

    dst_gguf.parent.mkdir(parents=True, exist_ok=True)
    free_b = shutil.disk_usage(dst_gguf.parent).free
    if free_b - total_out_bytes < int(min_free_gib * (1 << 30)):
        raise RuntimeError(
            f"Destination drive free-space guard failed: free={free_b/1024**3:.2f} GiB, "
            f"need={total_out_bytes/1024**3:.2f} GiB + min_free={min_free_gib:.1f} GiB"
        )

    tmp_path = dst_gguf.with_name(dst_gguf.name + ".part")
    t0 = time.monotonic()

    # Phase 1: Write header + pre-size file + copy all 69 sensitive non-expert tensors byte-exact
    with src_gguf.open("rb") as sf, tmp_path.open("wb") as df:
        df.write(hdr)
        df.seek(total_out_bytes - 1)
        df.write(b"\x00")
        for ot in out_tensors:
            if ot["action"] != "copy":
                continue
            sf.seek(ot["src_abs_off"])
            df.seek(dst_data_start + ot["dst_rel_off"])
            rem = ot["src_nbytes"]
            while rem > 0:
                chunk = sf.read(min(_COPY_CHUNK, rem))
                if not chunk:
                    raise IOError(f"Short read copying {ot['name']}")
                df.write(chunk)
                rem -= len(chunk)
        df.flush()

    # Phase 2: Invoke pure-MIT multi-threaded C++20 quantizer for each MXFP4 routed expert tensor
    tensor_metrics: list[dict] = []
    for idx, ot in enumerate(out_tensors):
        if ot["action"] != "quantize":
            continue
        k_cols = int(ot["dims"][0])
        n_rows = 1
        for d in ot["dims"][1:]:
            n_rows *= int(d)
        dst_abs = dst_data_start + ot["dst_rel_off"]
        cmd = [
            str(qexe),
            "--in", str(src_gguf),
            "--out", str(tmp_path),
            "--in-offset", str(ot["src_abs_off"]),
            "--out-offset", str(dst_abs),
            "--rows", str(n_rows),
            "--cols", str(k_cols),
            "--dst-type", t_norm,
        ]
        if threads > 0:
            cmd += ["--threads", str(threads)]
        qenv = os.environ.copy()
        if os.name == "nt":
            for cand in (
                r"C:\Program Files (x86)\Intel\oneAPI\compiler\latest\bin",
                r"C:\Program Files (x86)\Intel\oneAPI\compiler\latest\windows\bin",
                r"C:\Program Files\Intel\oneAPI\compiler\latest\bin",
            ):
                if os.path.isdir(cand) and cand not in qenv.get("PATH", ""):
                    qenv["PATH"] = cand + os.pathsep + qenv.get("PATH", "")
        tq = time.monotonic()
        r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", env=qenv)
        if r.returncode != 0:
            raise RuntimeError(f"architec-ds4-quant failed on {ot['name']} (rc={r.returncode}): {r.stderr}")
        m = json.loads(r.stdout.strip().splitlines()[-1])
        if int(m["out_bytes"]) != ot["dst_nbytes"]:
            raise RuntimeError(f"Byte count mismatch on {ot['name']}: {m['out_bytes']} != {ot['dst_nbytes']}")
        dt = time.monotonic() - tq
        tensor_metrics.append({
            "name": ot["name"],
            "rows": n_rows,
            "cols": k_cols,
            "src_bytes": ot["src_nbytes"],
            "dst_bytes": ot["dst_nbytes"],
            "cos_sim": m["cos_sim"],
            "rel_l2": m["rel_l2"],
            "elapsed_s": round(dt, 2),
        })
        if verbose:
            print(
                f"[ds4-quant-dspark] ({len(tensor_metrics)}/{n_quantized}) {ot['name']}: "
                f"{ot['src_nbytes']/1024**2:.1f} -> {ot['dst_nbytes']/1024**2:.1f} MiB "
                f"cos={m['cos_sim']:.5f} rel_l2={m['rel_l2']:.5f} ({dt:.1f}s)",
                flush=True,
            )

    os.replace(tmp_path, dst_gguf)

    # Phase 3: Re-parse output GGUF header & verify structural integrity
    ver_meta = parse_gguf_raw(dst_gguf)
    if ver_meta["n_tensors"] != meta["n_tensors"] or ver_meta["n_kv"] != meta["n_kv"]:
        raise RuntimeError("Output GGUF tensor/KV count mismatch")
    actual_sz = dst_gguf.stat().st_size
    if actual_sz != total_out_bytes:
        raise RuntimeError(f"Output GGUF size mismatch: {actual_sz} != {total_out_bytes}")

    mean_cos = sum(m["cos_sim"] for m in tensor_metrics) / len(tensor_metrics)
    min_cos = min(m["cos_sim"] for m in tensor_metrics)
    src_sz = src_gguf.stat().st_size
    summary = {
        "tool": "tools/ds4_quantize_dspark.py",
        "src_gguf": str(src_gguf),
        "dst_gguf": str(dst_gguf),
        "dst_type": t_norm,
        "dst_type_id": dst_type_id,
        "quantized_tensors": n_quantized,
        "copied_tensors": n_copied,
        "src_bytes": src_sz,
        "dst_bytes": actual_sz,
        "saved_bytes": src_sz - actual_sz,
        "saved_gib": round((src_sz - actual_sz) / (1024.0 ** 3), 3),
        "orig_expert_gib": round(orig_exp_bytes / (1024.0 ** 3), 3),
        "new_expert_gib": round(new_exp_bytes / (1024.0 ** 3), 3),
        "non_expert_gib": round(non_exp_bytes / (1024.0 ** 3), 3),
        "mean_cos_sim": round(mean_cos, 6),
        "min_cos_sim": round(min_cos, 6),
        "elapsed_s": round(time.monotonic() - t0, 2),
        "tensors": tensor_metrics,
    }
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Offline DSpark routed-expert quantizer (MXFP4 -> IQ2_XXS / IQ1_S)")
    ap.add_argument("--src", required=True, help="Source DSpark GGUF path (MXFP4 routed experts)")
    ap.add_argument("--dst", required=True, help="Destination compact DSpark GGUF path")
    ap.add_argument("--dst-type", choices=["IQ2_XXS", "IQ1_S", "IQ2_S"], default="IQ2_XXS",
                    help="Target quantization type for routed experts (default: IQ2_XXS)")
    ap.add_argument("--quant-exe", default=None, help="Path to architec-ds4-quant executable")
    ap.add_argument("--threads", type=int, default=0, help="Worker thread count (0 = auto)")
    ap.add_argument("--min-free-gib", type=float, default=20.0, help="Minimum free GiB guard on output drive")
    ap.add_argument("--low-impact", action="store_true", help="Run with BELOW_NORMAL process priority on Windows")
    ap.add_argument("--out-json", default=None, help="Optional JSON summary output path")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv)

    summary = quantize_dspark_gguf(
        Path(args.src),
        Path(args.dst),
        dst_type_name=args.dst_type,
        quant_exe=Path(args.quant_exe) if args.quant_exe else None,
        threads=args.threads,
        min_free_gib=args.min_free_gib,
        low_impact=args.low_impact,
        verbose=not args.quiet,
    )
    text = json.dumps(summary, ensure_ascii=False, indent=2)
    if args.out_json:
        p = Path(args.out_json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text + "\n", encoding="utf-8")
    print(text, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
