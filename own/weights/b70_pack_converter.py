# Origin: own (ArcHitecture)
"""Offline B70 (.b70w v1) weight layout converter for native MoE packs and future offline model updates.

Converts GGUF-slice expert blobs (from `native_experts.txt` + `experts.bin`) into B70 Xe2 sg=16 coalesced
planar-tiled weights (`scales_f16` plane + `qs_i8` plane packed for `(row_tile16, k_blk32, step8, lane16)` 64-byte
coalesced dp4a/XMX loads). Currently specializes `down` matrices (IQ4_NL type 20, Q2_0 type 42) with exact integer
code preservation and zero quantization loss.
"""
from __future__ import annotations

import argparse
import hashlib
import math
import os
import struct
import sys
from dataclasses import dataclass
from pathlib import Path

B70W_MAGIC = b"B70W"
B70W_VERSION = 1
B70W_HEADER_BYTES = 4096
B70W_DEFAULT_ALIGN = 2 << 20  # 2 MiB
ROW_TILE = 16
K_BLOCK = 32

TYPE_IQ3_XXS = 18
TYPE_IQ4_NL = 20
TYPE_IQ3_S = 21
TYPE_IQ2_S = 22
TYPE_Q2_0 = 42

ROLE_DOWN = 0
ROLE_GATE = 1
ROLE_UP = 2

KVALUES_IQ4NL = (-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113)
HEADER_FMT = "<4s7I4Q8s"
HEADER_PAD = B70W_HEADER_BYTES - struct.calcsize(HEADER_FMT)
ENTRY_FMT = "<6I4Q"
assert struct.calcsize(ENTRY_FMT) == 56


@dataclass(frozen=True)
class LayerSpec:
    layer: int
    gu_type: int
    d_type: int
    offset: int
    blob_bytes: int
    gate_off: int
    up_off: int
    down_off: int
    n_expert: int
    n_embd: int
    n_ff: int


def align_up(v: int, a: int) -> int:
    return ((v + a - 1) // a) * a if a > 0 else v


def f16_bits_to_f32(u16: int) -> float:
    return struct.unpack("<e", struct.pack("<H", u16 & 0xFFFF))[0]


def parse_native_experts(path: Path, n_embd: int = 2560, n_ff: int = 640) -> tuple[int, list[LayerSpec]]:
    """Parse XeStrata `native_experts.txt` (`xs1`) metadata."""
    lines = path.read_text(encoding="utf-8").splitlines()
    n_expert = 512
    specs: list[LayerSpec] = []
    for ln in lines:
        s = ln.strip()
        if not s:
            continue
        if s.startswith("#"):
            if "n_expert " in s:
                tail = s.split("n_expert ", 1)[1]
                n_expert = int(tail.split(",", 1)[0].split(")", 1)[0].strip())
            continue
        parts = s.split()
        if len(parts) < 8:
            continue
        layer = int(parts[0])
        gu_type = int(parts[1])
        d_type = int(parts[2])
        offset = int(parts[3])
        blob_bytes = int(parts[4])
        # Header columns: layer gu_type d_type offset blob_bytes gate_off up_off down_off ...
        # Note: in native_experts.txt v2+, cols 5/6/7 hold absolute shard offsets; intra-blob offsets come from format.
        gate_off = int(parts[5])
        up_off_col = int(parts[6])
        down_off_col = int(parts[7])
        # Recompute exact intra-blob byte sizes for down (type 20=IQ4_NL 18B/32, type 42=Q2_0 18B/64)
        down_row_bytes = _row_bytes(d_type, n_ff)
        down_bytes = n_embd * down_row_bytes
        gu_bytes_each = (blob_bytes - down_bytes) // 2
        if gu_bytes_each * 2 + down_bytes != blob_bytes:
            raise ValueError(f"layer {layer}: cannot split blob_bytes={blob_bytes} vs down_bytes={down_bytes}")
        specs.append(
            LayerSpec(
                layer=layer,
                gu_type=gu_type,
                d_type=d_type,
                offset=offset,
                blob_bytes=blob_bytes,
                gate_off=0,
                up_off=gu_bytes_each,
                down_off=2 * gu_bytes_each,
                n_expert=n_expert,
                n_embd=n_embd,
                n_ff=n_ff,
            )
        )
    if not specs:
        raise ValueError(f"no layer specs parsed from {path}")
    return n_expert, specs


def _row_bytes(ggml_type: int, cols: int) -> int:
    if ggml_type == TYPE_IQ4_NL:
        assert cols % 32 == 0
        return (cols // 32) * 18
    if ggml_type == TYPE_Q2_0:
        assert cols % 64 == 0
        return (cols // 64) * 18
    if ggml_type == TYPE_IQ3_XXS:
        assert cols % 256 == 0
        return (cols // 256) * 98
    if ggml_type == TYPE_IQ3_S:
        assert cols % 256 == 0
        return (cols // 256) * 110
    if ggml_type == TYPE_IQ2_S:
        assert cols % 256 == 0
        return (cols // 256) * 82
    raise ValueError(f"unsupported ggml_type={ggml_type}")


def decode_down_matrix_planar(src: bytes | memoryview, ggml_type: int, rows: int, cols: int) -> tuple[bytearray, bytearray]:
    """Decode `down` matrix [rows, cols] (IQ4_NL or Q2_0) losslessly into (scales_u16_plain, qs_i8_plain) [rows, cols/32]."""
    assert rows % ROW_TILE == 0 and cols % K_BLOCK == 0
    k_blks = cols // K_BLOCK
    r_bytes = _row_bytes(ggml_type, cols)
    assert len(src) == rows * r_bytes

    scales_plain = bytearray(rows * k_blks * 2)
    qs_plain = bytearray(rows * cols)
    mv = memoryview(src)

    if ggml_type == TYPE_IQ4_NL:
        tbl = KVALUES_IQ4NL
        for r in range(rows):
            row_off = r * r_bytes
            sc_dst_off = r * k_blks * 2
            q_dst_off = r * cols
            for kb in range(k_blks):
                bo = row_off + kb * 18
                scales_plain[sc_dst_off + 2 * kb : sc_dst_off + 2 * kb + 2] = mv[bo : bo + 2]
                qs_src = mv[bo + 2 : bo + 18]
                qo = q_dst_off + kb * 32
                for j in range(16):
                    b = qs_src[j]
                    qs_plain[qo + j] = tbl[b & 0x0F] & 0xFF
                    qs_plain[qo + 16 + j] = tbl[b >> 4] & 0xFF
    elif ggml_type == TYPE_Q2_0:
        n_b64 = cols // 64
        for r in range(rows):
            row_off = r * r_bytes
            sc_dst_off = r * k_blks * 2
            q_dst_off = r * cols
            for b64 in range(n_b64):
                bo = row_off + b64 * 18
                d_bytes = mv[bo : bo + 2]
                kb0 = 2 * b64
                scales_plain[sc_dst_off + 2 * kb0 : sc_dst_off + 2 * kb0 + 2] = d_bytes
                scales_plain[sc_dst_off + 2 * (kb0 + 1) : sc_dst_off + 2 * (kb0 + 1) + 2] = d_bytes
                qs_src = mv[bo + 2 : bo + 18]
                qo = q_dst_off + b64 * 64
                for j in range(16):
                    b = qs_src[j]
                    base = qo + 4 * j
                    qs_plain[base] = ((b & 3) - 1) & 0xFF
                    qs_plain[base + 1] = (((b >> 2) & 3) - 1) & 0xFF
                    qs_plain[base + 2] = (((b >> 4) & 3) - 1) & 0xFF
                    qs_plain[base + 3] = (((b >> 6) & 3) - 1) & 0xFF
    else:
        raise ValueError(f"decode_down_matrix_planar supports type 20 (IQ4_NL) and 42 (Q2_0), got {ggml_type}")

    return scales_plain, qs_plain


def tile_for_b70_sg16(scales_plain: bytes | bytearray, qs_plain: bytes | bytearray, rows: int, cols: int) -> tuple[bytearray, bytearray]:
    """Permute plain [rows, k_blks] / [rows, cols] into coalesced B70 sg=16 tile planes.

    - tiled_scales: (rt, kb, lane) -> uint16 (16 * 2B = 32B per tile-k)
    - tiled_qs:     (rt, kb, step8, lane, 4 bytes) -> (16 * 4B = 64B per step)
    """
    assert rows % ROW_TILE == 0 and cols % K_BLOCK == 0
    row_tiles = rows // ROW_TILE
    k_blks = cols // K_BLOCK

    tiled_sc = bytearray(len(scales_plain))
    tiled_qs = bytearray(len(qs_plain))

    for rt in range(row_tiles):
        r_base = rt * ROW_TILE
        for kb in range(k_blks):
            tile_idx = rt * k_blks + kb
            sc_tile_off = tile_idx * (ROW_TILE * 2)
            for lane in range(ROW_TILE):
                r = r_base + lane
                src_sc = (r * k_blks + kb) * 2
                tiled_sc[sc_tile_off + 2 * lane : sc_tile_off + 2 * lane + 2] = scales_plain[src_sc : src_sc + 2]
            qs_tile_off = tile_idx * (ROW_TILE * K_BLOCK)
            for step in range(8):
                step_off = qs_tile_off + step * (ROW_TILE * 4)
                k_off = kb * K_BLOCK + step * 4
                for lane in range(ROW_TILE):
                    r = r_base + lane
                    src_q = r * cols + k_off
                    dst_q = step_off + lane * 4
                    tiled_qs[dst_q : dst_q + 4] = qs_plain[src_q : src_q + 4]

    return tiled_sc, tiled_qs


def reference_down_value(raw_blob: bytes | memoryview, ggml_type: int, cols: int, row: int, col: int) -> float:
    """Reference float value directly from GGUF IQ4_NL/Q2_0 block (mirrors prefill_dequant_ref.hpp)."""
    r_bytes = _row_bytes(ggml_type, cols)
    row_off = row * r_bytes
    if ggml_type == TYPE_IQ4_NL:
        b = col // 32
        pos = col % 32
        bo = row_off + b * 18
        d = f16_bits_to_f32(raw_blob[bo] | (raw_blob[bo + 1] << 8))
        byte = raw_blob[bo + 2 + (pos % 16)]
        nib = (byte & 0x0F) if pos < 16 else (byte >> 4)
        return d * float(KVALUES_IQ4NL[nib])
    if ggml_type == TYPE_Q2_0:
        b = col // 64
        pos = col % 64
        bo = row_off + b * 18
        d = f16_bits_to_f32(raw_blob[bo] | (raw_blob[bo + 1] << 8))
        c = (raw_blob[bo + 2 + (pos // 4)] >> (2 * (pos % 4))) & 3
        return d * float(c - 1)
    raise ValueError(ggml_type)


def tiled_down_value(tiled_sc: bytes, tiled_qs: bytes, cols: int, row: int, col: int) -> float:
    k_blks = cols // K_BLOCK
    rt, lane = row // ROW_TILE, row % ROW_TILE
    kb, k_in = col // K_BLOCK, col % K_BLOCK
    step, sub = k_in // 4, k_in % 4
    tile_idx = rt * k_blks + kb
    sc_off = tile_idx * (ROW_TILE * 2) + 2 * lane
    d = f16_bits_to_f32(tiled_sc[sc_off] | (tiled_sc[sc_off + 1] << 8))
    q_off = tile_idx * (ROW_TILE * K_BLOCK) + step * (ROW_TILE * 4) + lane * 4 + sub
    q_signed = struct.unpack("b", bytes((tiled_qs[q_off],)))[0]
    return d * float(q_signed)


def verify_tiled_against_raw(raw_down: bytes, tiled_sc: bytes, tiled_qs: bytes, ggml_type: int, rows: int, cols: int) -> float:
    """Verify every element of the first 16 rows + strided spots across all rows; return max abs error (expected 0.0)."""
    max_err = 0.0
    check_rows = list(range(min(rows, 16))) + list(range(16, rows, max(1, rows // 16)))
    check_cols = list(range(min(cols, 64))) + list(range(64, cols, max(1, cols // 32)))
    for r in check_rows:
        for c in check_cols:
            ref = reference_down_value(raw_down, ggml_type, cols, r, c)
            got = tiled_down_value(tiled_sc, tiled_qs, cols, r, c)
            err = abs(ref - got)
            if err > max_err:
                max_err = err
    return max_err


def convert_pack(
    pack_dir: Path,
    out_path: Path,
    layers: list[int] | None = None,
    max_experts: int = 8,
    alignment: int = 4096,
    verify: bool = True,
) -> dict:
    """Convert selected layers/experts from `pack_dir` (`native_experts.txt` + `experts.bin`) to `.b70w` v1."""
    native_txt = pack_dir / "native_experts.txt"
    experts_bin = pack_dir / "experts.bin"
    n_expert, specs = parse_native_experts(native_txt)
    spec_by_layer = {s.layer: s for s in specs}
    sel_layers = sorted(spec_by_layer) if layers is None else layers
    n_exp = n_expert if max_experts <= 0 else min(max_experts, n_expert)
    n_embd = specs[0].n_embd
    n_ff = specs[0].n_ff

    pairs: list[tuple[LayerSpec, int]] = []
    for l in sel_layers:
        if l not in spec_by_layer:
            raise ValueError(f"layer {l} not found in {native_txt}")
        sp = spec_by_layer[l]
        for e in range(n_exp):
            pairs.append((sp, e))

    entry_count = len(pairs)
    table_offset = B70W_HEADER_BYTES
    table_bytes = entry_count * struct.calcsize(ENTRY_FMT)
    payload_offset = align_up(table_offset + table_bytes, alignment)

    src_hash = hashlib.sha256(native_txt.read_bytes()).digest()[:8]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    max_verify_err = 0.0
    entries_bytes = bytearray()

    with open(experts_bin, "rb") as fin, open(out_path, "wb") as fout:
        fout.write(b"\x00" * payload_offset)
        cur = payload_offset
        for sp, e in pairs:
            blob_start = sp.offset + e * sp.blob_bytes
            down_len = sp.blob_bytes - sp.down_off
            fin.seek(blob_start + sp.down_off)
            raw_down = fin.read(down_len)
            if len(raw_down) != down_len:
                raise IOError(f"short read at layer={sp.layer} expert={e}")
            sc_plain, qs_plain = decode_down_matrix_planar(raw_down, sp.d_type, n_embd, n_ff)
            sc_tiled, qs_tiled = tile_for_b70_sg16(sc_plain, qs_plain, n_embd, n_ff)
            if verify:
                err = verify_tiled_against_raw(raw_down, sc_tiled, qs_tiled, sp.d_type, n_embd, n_ff)
                if err > max_verify_err:
                    max_verify_err = err
                    if max_verify_err > 0.0:
                        raise AssertionError(f"verification mismatch at L{sp.layer} E{e}: {max_verify_err}")
            cur_aligned = align_up(cur, 64)
            if cur_aligned > cur:
                fout.write(b"\x00" * (cur_aligned - cur))
                cur = cur_aligned
            data_offset = cur
            qs_off_in_blob = align_up(len(sc_tiled), 64)
            fout.write(sc_tiled)
            if qs_off_in_blob > len(sc_tiled):
                fout.write(b"\x00" * (qs_off_in_blob - len(sc_tiled)))
            fout.write(qs_tiled)
            cur = data_offset + qs_off_in_blob + len(qs_tiled)
            entries_bytes += struct.pack(
                ENTRY_FMT,
                sp.layer,
                e,
                ROLE_DOWN,
                sp.d_type,
                n_embd,
                n_ff,
                data_offset,
                len(sc_tiled),
                qs_off_in_blob,
                len(qs_tiled),
            )
        total_bytes = cur
        hdr = struct.pack(
            HEADER_FMT,
            B70W_MAGIC,
            B70W_VERSION,
            1,  # down present
            len(specs),
            n_expert,
            n_embd,
            n_ff,
            entry_count,
            alignment,
            table_offset,
            payload_offset,
            total_bytes,
            src_hash,
        ) + (b"\x00" * HEADER_PAD)
        assert len(hdr) == B70W_HEADER_BYTES
        fout.seek(0)
        fout.write(hdr)
        fout.seek(table_offset)
        fout.write(entries_bytes)

    return {
        "out_path": str(out_path),
        "entry_count": entry_count,
        "total_bytes": total_bytes,
        "alignment": alignment,
        "max_verify_err": max_verify_err,
        "layers": sel_layers,
        "experts_per_layer": n_exp,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Convert native MoE expert pack to B70 (.b70w v1) planar-tiled layout.")
    ap.add_argument("--pack", required=True, help="Pack directory containing native_experts.txt and experts.bin")
    ap.add_argument("--out", required=True, help="Output .b70w file path")
    ap.add_argument("--layers", default="0,1", help="Comma-separated layer indices, or 'all'")
    ap.add_argument("--max-experts", type=int, default=8, help="Max experts per layer (<=0 means all)")
    ap.add_argument("--alignment", type=int, default=B70W_DEFAULT_ALIGN, help="Payload alignment bytes (default 2 MiB)")
    ap.add_argument("--no-verify", action="store_true", help="Skip element verification")
    a = ap.parse_args(argv)

    layers = None if a.layers.strip().lower() == "all" else [int(x) for x in a.layers.split(",") if x.strip()]
    res = convert_pack(
        Path(a.pack),
        Path(a.out),
        layers=layers,
        max_experts=a.max_experts,
        alignment=a.alignment,
        verify=not a.no_verify,
    )
    print(f"B70W OK entries={res['entry_count']} bytes={res['total_bytes']} max_err={res['max_verify_err']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
