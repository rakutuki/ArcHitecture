# Origin: own (ArcHitecture)
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
"""Phase XT-11D: Selective High-SNR Q4_K Dense Trunk Converter for ArcHitecture-X.

Reads a DS4 pack directory (`index.txt` v4 + `dense.bin`) strictly read-only and emits an
isolated, 4096-byte aligned `dense_<preset>.bin` + `index_<preset>.txt` + tensor SNR audit JSON
into `--out-dir` (leaving the source pack and 96 GiB `experts.bin` 100% untouched).

Presets:
  - `tier1_shexp`:
      Quantizes ONLY the 120 Shared Expert weights (`blk.{0..39}.ffn_{gate,up,down}_shexp.weight`)
      to Q4_K (type 12, 144 B / 256 elems; saves ~476 MB / ~+68 L1 slots).
  - `tier2_shexp_mla`:
      `tier1_shexp` + selected MLA large projections (`--mla-roles`, default `output_b,output_a,q_b`:
      `blk.{0..39}.attn_{output_b,output_a,q_b}.weight`, up to 240 tensors total; saves ~1.48 GB /
      ~+215 L1 slots).

Hard-protected sensitive tensors are unconditionally copied byte-exact and can NEVER be quantized.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ALIGN_BYTES = 4096
GGML_TYPE_F32 = 0
GGML_TYPE_Q8_0 = 8
GGML_TYPE_Q4_K = 12
GGML_TYPE_Q5_K = 13
GGML_TYPE_Q6_K = 14
GGML_TYPE_BF16 = 30

_SRC_TYPE_NAME: dict[int, str] = {
    GGML_TYPE_F32: "F32",
    GGML_TYPE_Q8_0: "Q8_0",
    GGML_TYPE_Q5_K: "Q5_K",
    GGML_TYPE_Q6_K: "Q6_K",
    GGML_TYPE_BF16: "BF16",
}

_COPY_CHUNK = 16 * 1024 * 1024
_EXPERT_STRIDE_BYTES_REF = 6914048  # p320 IQ1_S expert slot stride (for estimated L1 slot gain)

HARD_PROTECTED_EXACT: frozenset[str] = frozenset({
    "output.weight",
    "token_embd.weight",
    "output_norm.weight",
})

HARD_PROTECTED_SUBSTRINGS: tuple[str, ...] = (
    "ffn_gate_inp.weight",
    "attn_q_a.weight",
    "attn_kv.weight",
    "engram_kv",
    "engram_gate",
    "indexer.",
    "attn_compressor_",
    "hc_attn_",
    "hc_ffn_",
    "norm.weight",
    "exp_probs_b",
    "attn_sinks.weight",
)

VALID_MLA_ROLES: dict[str, str] = {
    "output_b": ".attn_output_b.weight",
    "q_b": ".attn_q_b.weight",
    "output_a": ".attn_output_a.weight",
}

SHEXP_SUFFIXES: tuple[str, ...] = (
    ".ffn_gate_shexp.weight",
    ".ffn_up_shexp.weight",
    ".ffn_down_shexp.weight",
)


def align_up(v: int, a: int = ALIGN_BYTES) -> int:
    return ((v + a - 1) // a) * a


def is_hard_protected_tensor(name: str) -> bool:
    """Return True for any tensor that MUST NEVER be re-quantized."""
    if name in HARD_PROTECTED_EXACT:
        return True
    if any(sub in name for sub in HARD_PROTECTED_SUBSTRINGS):
        return True
    if "norm" in name:
        return True
    return False


def parse_mla_roles(roles_csv: str) -> list[str]:
    if not roles_csv.strip():
        return []
    out: list[str] = []
    for tok in roles_csv.split(","):
        r = tok.strip().lower()
        if not r:
            continue
        if r not in VALID_MLA_ROLES:
            raise ValueError(f"Unknown MLA role {r!r}; expected subset of {sorted(VALID_MLA_ROLES)}")
        if r not in out:
            out.append(r)
    return out


def should_quantize_tensor(name: str, ggml_type: int, dims: list[int], preset: str, mla_roles: list[str]) -> bool:
    if is_hard_protected_tensor(name):
        return False
    if ggml_type not in _SRC_TYPE_NAME:
        return False
    if len(dims) < 2 or dims[0] <= 0 or (dims[0] % 256) != 0:
        return False
    if not name.startswith("blk."):
        return False
    if any(name.endswith(sfx) for sfx in SHEXP_SUFFIXES):
        return True
    if preset == "tier2_shexp_mla":
        for role in mla_roles:
            if name.endswith(VALID_MLA_ROLES[role]):
                return True
    return False


def q4k_nbytes(dims: list[int]) -> int:
    if not dims or (dims[0] % 256) != 0:
        raise ValueError(f"Q4_K requires dims[0] multiple of 256, got {dims}")
    rows = 1
    for d in dims[1:]:
        rows *= int(d)
    return rows * (int(dims[0]) // 256) * 144


def parse_index_v4(index_path: Path) -> tuple[list[str], list[dict]]:
    comments: list[str] = []
    entries: list[dict] = []
    has_v4 = False
    for raw_line in index_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("#"):
            comments.append(line)
            if "pack index v4" in line:
                has_v4 = True
            continue
        parts = line.split()
        if len(parts) < 6:
            continue
        name = parts[0]
        ggml_type = int(parts[1])
        offset = int(parts[2])
        nbytes = int(parts[3])
        ndims = int(parts[4])
        dims = [int(x) for x in parts[5 : 5 + ndims]]
        entries.append({
            "name": name,
            "type": ggml_type,
            "offset": offset,
            "nbytes": nbytes,
            "ndims": ndims,
            "dims": dims,
        })
    if not has_v4:
        raise ValueError(f"Not a valid pack index v4 file: {index_path}")
    return comments, entries


def find_quant_exe(explicit: Path | None = None) -> Path:
    if explicit is not None:
        if not explicit.is_file():
            raise FileNotFoundError(f"architec-ds4-quant not found: {explicit}")
        return explicit
    root = Path(__file__).resolve().parents[1]
    for sub in ("build", "build_258v", "build-release", "."):
        for nm in ("architec-ds4-quant.exe", "architec-ds4-quant"):
            p = root / sub / nm
            if p.is_file():
                return p
    raise FileNotFoundError("architec-ds4-quant executable not found; pass --quant-exe")


def convert_dense_trunk(
    pack_dir: Path,
    out_dir: Path,
    *,
    preset: str = "tier1_shexp",
    mla_roles: list[str] | None = None,
    quant_exe: Path | None = None,
    threads: int = 0,
    min_free_gib: float = 15.0,
    tag: str = "",
    compute_sha256: bool = True,
    verbose: bool = True,
) -> dict:
    if preset not in ("tier1_shexp", "tier2_shexp_mla"):
        raise ValueError(f"Unknown preset {preset!r}")
    roles = mla_roles if mla_roles is not None else (["output_b", "output_a", "q_b"] if preset == "tier2_shexp_mla" else [])

    src_index = pack_dir / "index.txt"
    src_dense = pack_dir / "dense.bin"
    if not src_index.is_file() or not src_dense.is_file():
        raise FileNotFoundError(f"Source pack missing index.txt or dense.bin in {pack_dir}")

    suffix = tag if tag else preset
    out_dir.mkdir(parents=True, exist_ok=True)
    dst_dense = out_dir / f"dense_{suffix}.bin"
    dst_index = out_dir / f"index_{suffix}.txt"
    if dst_dense.resolve() == src_dense.resolve() or dst_index.resolve() == src_index.resolve():
        raise ValueError("Destination must NOT overwrite source pack dense.bin / index.txt")

    qexe = find_quant_exe(quant_exe)
    _comments, entries = parse_index_v4(src_index)

    plan: list[dict] = []
    cur_off = 0
    n_quant = 0
    n_copy = 0
    src_target_bytes = 0
    dst_target_bytes = 0

    for e in entries:
        cur_off = align_up(cur_off, ALIGN_BYTES)
        do_q = should_quantize_tensor(e["name"], e["type"], e["dims"], preset, roles)
        if do_q:
            new_nb = q4k_nbytes(e["dims"])
            plan.append({
                **e,
                "action": "quantize",
                "dst_type": GGML_TYPE_Q4_K,
                "dst_offset": cur_off,
                "dst_nbytes": new_nb,
            })
            n_quant += 1
            src_target_bytes += e["nbytes"]
            dst_target_bytes += new_nb
        else:
            plan.append({
                **e,
                "action": "copy",
                "dst_type": e["type"],
                "dst_offset": cur_off,
                "dst_nbytes": e["nbytes"],
            })
            n_copy += 1
        cur_off += plan[-1]["dst_nbytes"]

    total_pool = align_up(cur_off, ALIGN_BYTES)
    if n_quant == 0:
        raise RuntimeError(f"No tensors matched preset={preset} roles={roles} in {src_index}")

    free_b = shutil.disk_usage(out_dir).free
    if free_b - total_pool < int(min_free_gib * (1 << 30)):
        raise RuntimeError(
            f"Destination drive free-space guard failed: free={free_b/1024**3:.2f} GiB, "
            f"need={total_pool/1024**3:.2f} GiB + min_free={min_free_gib:.1f} GiB"
        )

    tmp_dense = dst_dense.with_name(dst_dense.name + ".part")
    t0 = time.monotonic()

    # Phase 1: Pre-size destination pool & copy all untouched/protected tensors byte-exact
    with src_dense.open("rb") as sf, tmp_dense.open("wb") as df:
        df.seek(total_pool - 1)
        df.write(b"\x00")
        for item in plan:
            if item["action"] != "copy":
                continue
            sf.seek(item["offset"])
            df.seek(item["dst_offset"])
            rem = item["nbytes"]
            while rem > 0:
                chunk = sf.read(min(_COPY_CHUNK, rem))
                if not chunk:
                    raise IOError(f"Short read copying {item['name']}")
                df.write(chunk)
                rem -= len(chunk)
        df.flush()

    # Phase 2: Invoke pure-MIT multi-threaded C++20 Q4_K quantizer per target tensor
    qenv = os.environ.copy()
    if os.name == "nt":
        for cand in (
            r"C:\Program Files (x86)\Intel\oneAPI\compiler\latest\bin",
            r"C:\Program Files (x86)\Intel\oneAPI\compiler\latest\windows\bin",
            r"C:\Program Files\Intel\oneAPI\compiler\latest\bin",
        ):
            if os.path.isdir(cand) and cand not in qenv.get("PATH", ""):
                qenv["PATH"] = cand + os.pathsep + qenv.get("PATH", "")

    tensor_metrics: list[dict] = []
    for item in plan:
        if item["action"] != "quantize":
            continue
        k_cols = int(item["dims"][0])
        n_rows = 1
        for d in item["dims"][1:]:
            n_rows *= int(d)
        src_type_name = _SRC_TYPE_NAME[item["type"]]
        cmd = [
            str(qexe),
            "--in", str(src_dense),
            "--out", str(tmp_dense),
            "--in-offset", str(item["offset"]),
            "--out-offset", str(item["dst_offset"]),
            "--rows", str(n_rows),
            "--cols", str(k_cols),
            "--src-type", src_type_name,
            "--dst-type", "Q4_K",
        ]
        if threads > 0:
            cmd += ["--threads", str(threads)]
        tq = time.monotonic()
        r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", env=qenv)
        if r.returncode != 0:
            raise RuntimeError(f"architec-ds4-quant failed on {item['name']} (rc={r.returncode}): {r.stderr}")
        m = json.loads(r.stdout.strip().splitlines()[-1])
        if int(m["out_bytes"]) != item["dst_nbytes"]:
            raise RuntimeError(f"Byte mismatch on {item['name']}: {m['out_bytes']} != {item['dst_nbytes']}")
        dt = time.monotonic() - tq
        tensor_metrics.append({
            "name": item["name"],
            "src_type": src_type_name,
            "dst_type": "Q4_K",
            "rows": n_rows,
            "cols": k_cols,
            "src_bytes": item["nbytes"],
            "dst_bytes": item["dst_nbytes"],
            "cos_sim": float(m["cos_sim"]),
            "rel_l2": float(m["rel_l2"]),
            "elapsed_s": round(dt, 3),
        })
        if verbose and (len(tensor_metrics) % 20 == 0 or len(tensor_metrics) == n_quant):
            print(
                f"[ds4-quant-dense] ({len(tensor_metrics)}/{n_quant}) {item['name']} "
                f"({src_type_name}->Q4_K) cos={m['cos_sim']:.5f} rel_l2={m['rel_l2']:.5f}",
                flush=True,
            )

    os.replace(tmp_dense, dst_dense)

    sha_hex = "0" * 64
    if compute_sha256:
        h = hashlib.sha256()
        with dst_dense.open("rb") as df:
            while True:
                c = df.read(_COPY_CHUNK)
                if not c:
                    break
                h.update(c)
        sha_hex = h.hexdigest()

    # Phase 3: Write pack index v4 matching dst_dense exactly
    idx_lines = [
        f"# architec pack index v4 -- Phase XT-11D selective Q4_K ({preset}, mla_roles={','.join(roles) or 'none'})",
        f"# align {ALIGN_BYTES} pool {total_pool} tensors {len(plan)} sha256 {sha_hex}",
    ]
    for item in plan:
        dims_str = " ".join(str(d) for d in item["dims"])
        idx_lines.append(
            f"{item['name']} {item['dst_type']} {item['dst_offset']} {item['dst_nbytes']} {item['ndims']} {dims_str}"
        )
    dst_index.write_text("\n".join(idx_lines) + "\n", encoding="utf-8")

    # Aggregate role breakdown & SNR statistics
    by_role: dict[str, list[dict]] = {}
    for tm in tensor_metrics:
        parts = tm["name"].split(".")
        role = ".".join(parts[2:]) if len(parts) >= 3 else tm["name"]
        by_role.setdefault(role, []).append(tm)
    role_summary = {
        role: {
            "count": len(items),
            "mean_cos_sim": round(sum(x["cos_sim"] for x in items) / len(items), 6),
            "min_cos_sim": round(min(x["cos_sim"] for x in items), 6),
            "mean_rel_l2": round(sum(x["rel_l2"] for x in items) / len(items), 6),
            "max_rel_l2": round(max(x["rel_l2"] for x in items), 6),
            "saved_mb": round(sum(x["src_bytes"] - x["dst_bytes"] for x in items) / 1e6, 2),
        }
        for role, items in sorted(by_role.items())
    }

    src_sz = src_dense.stat().st_size
    dst_sz = dst_dense.stat().st_size
    saved_b = src_sz - dst_sz
    mean_cos = sum(x["cos_sim"] for x in tensor_metrics) / len(tensor_metrics)
    min_cos = min(x["cos_sim"] for x in tensor_metrics)
    max_rel = max(x["rel_l2"] for x in tensor_metrics)

    return {
        "origin": "own (ArcHitecture)",
        "tool": "tools/ds4_quantize_dense_trunk.py",
        "preset": preset,
        "mla_roles": roles,
        "src_pack_dir": str(pack_dir),
        "dst_dense_bin": str(dst_dense),
        "dst_index_txt": str(dst_index),
        "dst_sha256": sha_hex,
        "quantized_tensors": n_quant,
        "copied_tensors": n_copy,
        "src_dense_bytes": src_sz,
        "dst_dense_bytes": dst_sz,
        "saved_bytes": saved_b,
        "saved_mb": round(saved_b / 1e6, 2),
        "saved_gib": round(saved_b / (1024.0 ** 3), 3),
        "est_l1_slot_gain": int(saved_b // _EXPERT_STRIDE_BYTES_REF),
        "mean_cos_sim": round(mean_cos, 6),
        "min_cos_sim": round(min_cos, 6),
        "max_rel_l2": round(max_rel, 6),
        "role_summary": role_summary,
        "elapsed_s": round(time.monotonic() - t0, 2),
        "tensors": tensor_metrics,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Phase XT-11D: Selective High-SNR Q4_K Dense Trunk Converter (read-only source pack)."
    )
    ap.add_argument("--pack-dir", required=True, help="Source DS4 pack directory (read-only)")
    ap.add_argument("--out-dir", required=True, help="Isolated output directory for dense_*.bin & index_*.txt")
    ap.add_argument("--preset", choices=["tier1_shexp", "tier2_shexp_mla"], default="tier1_shexp")
    ap.add_argument("--mla-roles", default="output_b,output_a,q_b",
                    help="Comma-separated MLA roles for tier2_shexp_mla (subset of output_b,output_a,q_b)")
    ap.add_argument("--tag", default="", help="Optional filename suffix override (default: preset name)")
    ap.add_argument("--quant-exe", default="", help="Path to architec-ds4-quant executable")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--min-free-gib", type=float, default=15.0)
    ap.add_argument("--no-sha256", action="store_true", help="Skip SHA-256 computation for faster staging runs")
    ap.add_argument("--out-json", default="", help="Optional audit JSON output path")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv)

    roles = parse_mla_roles(args.mla_roles) if args.preset == "tier2_shexp_mla" else []
    summary = convert_dense_trunk(
        Path(args.pack_dir),
        Path(args.out_dir),
        preset=args.preset,
        mla_roles=roles,
        quant_exe=Path(args.quant_exe) if args.quant_exe else None,
        threads=args.threads,
        min_free_gib=args.min_free_gib,
        tag=args.tag,
        compute_sha256=not args.no_sha256,
        verbose=not args.quiet,
    )
    compact = {k: v for k, v in summary.items() if k != "tensors"}
    if args.out_json:
        p = Path(args.out_json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(compact, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
