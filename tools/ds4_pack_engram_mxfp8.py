# Origin: own (ArcHitecture)
"""1-pass streaming packer for official DeepSeek-V4.1-Flash-1214 MXFP8 Engram shards.

Interleaves official safetensors:
  - model-00047-of-00048.safetensors (L01: layers.1.engram.embed.weight [N1, 256] F8_E4M3 + embed.scale [N1, 8] UE8M0)
  - model-00048-of-00048.safetensors (L14: layers.14.engram.embed.weight [N2, 256] F8_E4M3 + embed.scale [N2, 8] UE8M0)

into a single Direct-I/O-friendly packed binary (`engram_mxfp8.bin`):
  - Header: 4096 B sector-aligned (`DS4ENGM8`, v1, row_bytes=264, table_offset=4096, n_rows_l01, n_rows_l14, n_rows_total)
  - Payload: `n_rows_total` rows of 264 B each = [256 B F8_E4M3FN weights | 8 B UE8M0 scales (1 per 32 elems)]

Peak RAM contract (< 4 GiB):
  - Only one layer's `embed.scale` (~2.86 GiB for 384M rows) is loaded into RAM at a time.
  - `embed.weight` (~91.55 GiB/layer) is streamed in 64 MiB (= 262,144 rows) sequential chunks directly to output.
  - Immediately frees L01 scale buffer before processing L14.

Zero mandatory third-party dependencies (optional numpy accelerates row interleaving when installed).
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import struct
import sys
import time
from pathlib import Path

try:
    import numpy as np  # type: ignore
except ImportError:
    np = None  # pragma: no cover

MAGIC = b"DS4ENGM8"
HEADER_BYTES = 4096
VERSION = 1
ROW_BYTES = 264
DIM = 256
GROUP_SIZE = 32
SCALE_BYTES = DIM // GROUP_SIZE  # 8
CHUNK_ROWS = (64 * 1024 * 1024) // DIM  # 262,144 rows = exactly 64 MiB of F8_E4M3 weights

# Build exact IEEE-754 FP8 E4M3FN -> FP32 LUT (bias=7, no Inf, 0x7F/0xFF=NaN -> 0.0f guard)
def _build_fp8_e4m3_lut() -> tuple[float, ...]:
    lut = [0.0] * 256
    for b in range(256):
        sign = -1.0 if (b & 0x80) else 1.0
        exp = (b >> 3) & 0xF
        mant = b & 0x7
        if exp == 0:
            val = sign * (mant / 512.0)
        elif exp == 15 and mant == 7:
            val = 0.0  # NaN safety guard
        else:
            bits = ((b >> 7) << 31) | ((exp + 120) << 23) | (mant << 20)
            val = struct.unpack("<f", struct.pack("<I", bits))[0]
        # Preserve exact float32 value
        lut[b] = struct.unpack("<f", struct.pack("<f", val))[0]
    return tuple(lut)


def _build_ue8m0_lut() -> tuple[float, ...]:
    lut = [0.0] * 256
    lut[0] = struct.unpack("<f", struct.pack("<I", 0x00400000))[0]  # 2^-127
    for e in range(1, 255):
        lut[e] = struct.unpack("<f", struct.pack("<I", e << 23))[0]  # 2^(e-127)
    lut[255] = 0.0  # 0xFF NaN safety guard
    return tuple(lut)


FP8_E4M3_LUT = _build_fp8_e4m3_lut()
UE8M0_LUT = _build_ue8m0_lut()


def dequant_mxfp8_row_f32(row_bytes: bytes | bytearray | memoryview) -> list[float]:
    """Exact FP32 reference dequantizer matching Xe2 SYCL `EngramDequantMXFP8Kernel` (0-ULP)."""
    if len(row_bytes) < ROW_BYTES:
        raise ValueError(f"MXFP8 row must be >= {ROW_BYTES} bytes, got {len(row_bytes)}")
    out = [0.0] * DIM
    scales = [UE8M0_LUT[row_bytes[DIM + g]] for g in range(SCALE_BYTES)]
    for d in range(DIM):
        val = FP8_E4M3_LUT[row_bytes[d]] * scales[d >> 5]
        try:
            out[d] = struct.unpack("<f", struct.pack("<f", val))[0]
        except OverflowError:
            out[d] = math.copysign(math.inf, val)
    return out


def read_safetensors_header(path: Path) -> tuple[dict, int]:
    """Parse safetensors JSON header and return `(meta_dict, data_base_offset)`."""
    with path.open("rb") as f:
        hdr_len_raw = f.read(8)
        if len(hdr_len_raw) != 8:
            raise ValueError(f"Truncated safetensors header length in {path}")
        hdr_len = struct.unpack("<Q", hdr_len_raw)[0]
        if hdr_len == 0 or hdr_len > 256 * 1024 * 1024:
            raise ValueError(f"Invalid safetensors header length {hdr_len} in {path}")
        hdr_bytes = f.read(hdr_len)
        if len(hdr_bytes) != hdr_len:
            raise ValueError(f"Truncated safetensors header JSON in {path}")
    meta = json.loads(hdr_bytes.decode("utf-8"))
    return meta, 8 + hdr_len


def find_engram_tensor_pair(meta: dict, layer_hint: int | None = None) -> tuple[str, str]:
    """Locate `(embed.weight, embed.scale)` keys inside a safetensors header."""
    w_keys = [k for k in meta.keys() if k != "__metadata__" and k.endswith("engram.embed.weight")]
    s_keys = [k for k in meta.keys() if k != "__metadata__" and k.endswith("engram.embed.scale")]
    if layer_hint is not None:
        w_pref = [k for k in w_keys if f".{layer_hint}." in k or k.startswith(f"layers.{layer_hint}.")]
        s_pref = [k for k in s_keys if f".{layer_hint}." in k or k.startswith(f"layers.{layer_hint}.")]
        if w_pref and s_pref:
            return w_pref[0], s_pref[0]
    if len(w_keys) == 1 and len(s_keys) == 1:
        return w_keys[0], s_keys[0]
    raise KeyError(f"Could not unambiguously find engram embed weight/scale keys: w={w_keys}, s={s_keys}")


def validate_pair(meta: dict, w_key: str, s_key: str) -> tuple[int, tuple[int, int], tuple[int, int]]:
    wm = meta[w_key]
    sm = meta[s_key]
    w_shape = wm["shape"]
    s_shape = sm["shape"]
    if len(w_shape) != 2 or w_shape[1] != DIM:
        raise ValueError(f"{w_key}: expected shape [N, {DIM}], got {w_shape}")
    if len(s_shape) != 2 or s_shape[0] != w_shape[0] or s_shape[1] != SCALE_BYTES:
        raise ValueError(f"{s_key}: expected shape [{w_shape[0]}, {SCALE_BYTES}], got {s_shape}")
    n_rows = int(w_shape[0])
    w_off0, w_off1 = int(wm["data_offsets"][0]), int(wm["data_offsets"][1])
    s_off0, s_off1 = int(sm["data_offsets"][0]), int(sm["data_offsets"][1])
    if w_off1 - w_off0 != n_rows * DIM:
        raise ValueError(f"{w_key}: byte size mismatch ({w_off1 - w_off0} != {n_rows * DIM})")
    if s_off1 - s_off0 != n_rows * SCALE_BYTES:
        raise ValueError(f"{s_key}: byte size mismatch ({s_off1 - s_off0} != {n_rows * SCALE_BYTES})")
    return n_rows, (w_off0, w_off1), (s_off0, s_off1)


def build_header(n_rows_l01: int, n_rows_l14: int, flags: int = 1) -> bytes:
    """Build 4096 B sector-aligned DS4ENGM8 header."""
    n_total = n_rows_l01 + n_rows_l14
    hdr = struct.pack(
        "<8sIIIIQQQQI",
        MAGIC,
        VERSION,
        ROW_BYTES,
        DIM,
        GROUP_SIZE,
        HEADER_BYTES,
        n_rows_l01,
        n_rows_l14,
        n_total,
        flags,
    )
    assert len(hdr) <= HEADER_BYTES
    return hdr + b"\x00" * (HEADER_BYTES - len(hdr))


def parse_header(buf: bytes) -> dict:
    if len(buf) < 64:
        raise ValueError("Header buffer too short")
    magic, ver, rb, dim, gs, toff, n1, n14, ntot, flags = struct.unpack_from("<8sIIIIQQQQI", buf, 0)
    if magic != MAGIC:
        raise ValueError(f"Bad magic: {magic!r}")
    return {
        "magic": magic.decode("ascii"),
        "version": ver,
        "row_bytes": rb,
        "dim": dim,
        "group_size": gs,
        "table_offset": toff,
        "n_rows_l01": n1,
        "n_rows_l14": n14,
        "n_rows_total": ntot,
        "flags": flags,
    }


def _interleave_chunk(w_buf: bytes | bytearray, s_view: memoryview, n_rows: int) -> bytes | bytearray:
    if np is not None:
        w_arr = np.frombuffer(w_buf, dtype=np.uint8).reshape(n_rows, DIM)
        s_arr = np.frombuffer(s_view, dtype=np.uint8).reshape(n_rows, SCALE_BYTES)
        out = np.empty((n_rows, ROW_BYTES), dtype=np.uint8)
        out[:, :DIM] = w_arr
        out[:, DIM:] = s_arr
        return out.tobytes()
    out_b = bytearray(n_rows * ROW_BYTES)
    mv_w = memoryview(w_buf)
    mv_o = memoryview(out_b)
    for r in range(n_rows):
        o0 = r * ROW_BYTES
        w0 = r * DIM
        s0 = r * SCALE_BYTES
        mv_o[o0 : o0 + DIM] = mv_w[w0 : w0 + DIM]
        mv_o[o0 + DIM : o0 + ROW_BYTES] = s_view[s0 : s0 + SCALE_BYTES]
    return out_b


def stream_pack_layer(
    shard_path: Path,
    base_off: int,
    n_rows: int,
    w_span: tuple[int, int],
    s_span: tuple[int, int],
    out_f,
    chunk_rows: int = CHUNK_ROWS,
    label: str = "L01",
    verbose: bool = True,
) -> None:
    t0 = time.monotonic()
    s_bytes_total = n_rows * SCALE_BYTES
    if verbose:
        print(
            f"[ds4-mxfp8-pack] {label}: loading embed.scale ({s_bytes_total / (1024**3):.3f} GiB, "
            f"{n_rows:,} rows) from {shard_path.name}...",
            flush=True,
        )
    scale_buf = bytearray(s_bytes_total)
    with shard_path.open("rb") as sf:
        sf.seek(base_off + s_span[0])
        mv_s = memoryview(scale_buf)
        got_s = 0
        while got_s < s_bytes_total:
            n = sf.readinto(mv_s[got_s : min(s_bytes_total, got_s + 64 * 1024 * 1024)])
            if not n:
                raise IOError(f"{label}: unexpected EOF while reading embed.scale at {got_s}/{s_bytes_total}")
            got_s += n

        sf.seek(base_off + w_span[0])
        done_rows = 0
        next_log = max(chunk_rows * 16, n_rows // 10)
        w_chunk_buf = bytearray(min(chunk_rows, n_rows) * DIM)
        while done_rows < n_rows:
            take = min(chunk_rows, n_rows - done_rows)
            want_w = take * DIM
            if len(w_chunk_buf) != want_w:
                w_chunk_buf = bytearray(want_w)
            got_w = 0
            mv_w = memoryview(w_chunk_buf)
            while got_w < want_w:
                n = sf.readinto(mv_w[got_w:want_w])
                if not n:
                    raise IOError(f"{label}: unexpected EOF while reading embed.weight at row {done_rows}")
                got_w += n
            s_slice = mv_s[done_rows * SCALE_BYTES : (done_rows + take) * SCALE_BYTES]
            interleaved = _interleave_chunk(w_chunk_buf, s_slice, take)
            out_f.write(interleaved)
            done_rows += take
            if verbose and (done_rows >= next_log or done_rows == n_rows):
                dt = max(1e-6, time.monotonic() - t0)
                gb_s = (done_rows * ROW_BYTES) / (1024.0 ** 3) / dt
                print(
                    f"[ds4-mxfp8-pack] {label}: {done_rows:,}/{n_rows:,} rows "
                    f"({100.0 * done_rows / n_rows:.1f}%) @ {gb_s:.2f} GiB/s",
                    flush=True,
                )
                next_log += max(chunk_rows * 16, n_rows // 10)
        mv_s.release()
    del scale_buf
    gc.collect()


def verify_packed_samples(
    out_path: Path,
    l01_path: Path,
    l01_base: int,
    l01_rows: int,
    l01_w: tuple[int, int],
    l01_s: tuple[int, int],
    l14_path: Path,
    l14_base: int,
    l14_rows: int,
    l14_w: tuple[int, int],
    l14_s: tuple[int, int],
    n_samples: int = 16,
    seed: int = 42,
) -> None:
    rng = random.Random(seed)
    with out_path.open("rb") as of, l01_path.open("rb") as f1, l14_path.open("rb") as f14:
        hdr = parse_header(of.read(HEADER_BYTES))
        assert hdr["row_bytes"] == ROW_BYTES
        assert hdr["n_rows_l01"] == l01_rows
        assert hdr["n_rows_l14"] == l14_rows
        assert hdr["n_rows_total"] == l01_rows + l14_rows
        toff = hdr["table_offset"]

        checks = []
        if l01_rows > 0:
            checks.append((0, f1, l01_base, l01_w[0], l01_s[0], 0))
            checks.append((l01_rows - 1, f1, l01_base, l01_w[0], l01_s[0], l01_rows - 1))
            for _ in range(max(1, n_samples // 2)):
                r = rng.randrange(l01_rows)
                checks.append((r, f1, l01_base, l01_w[0], l01_s[0], r))
        if l14_rows > 0:
            checks.append((l01_rows, f14, l14_base, l14_w[0], l14_s[0], 0))
            checks.append((l01_rows + l14_rows - 1, f14, l14_base, l14_w[0], l14_s[0], l14_rows - 1))
            for _ in range(max(1, n_samples // 2)):
                r = rng.randrange(l14_rows)
                checks.append((l01_rows + r, f14, l14_base, l14_w[0], l14_s[0], r))

        for global_row, sf, base, w0, s0, local_row in checks:
            of.seek(toff + global_row * ROW_BYTES)
            got = of.read(ROW_BYTES)
            sf.seek(base + w0 + local_row * DIM)
            exp_w = sf.read(DIM)
            sf.seek(base + s0 + local_row * SCALE_BYTES)
            exp_s = sf.read(SCALE_BYTES)
            if got != exp_w + exp_s:
                raise AssertionError(f"Mismatch at global_row={global_row} (local={local_row})")


def pack_engram_mxfp8(
    l01_shard: Path,
    l14_shard: Path,
    output_path: Path,
    chunk_rows: int = CHUNK_ROWS,
    verify_samples: int = 16,
    verbose: bool = True,
) -> dict:
    m1, b1 = read_safetensors_header(l01_shard)
    m14, b14 = read_safetensors_header(l14_shard)
    w1_key, s1_key = find_engram_tensor_pair(m1, layer_hint=1)
    w14_key, s14_key = find_engram_tensor_pair(m14, layer_hint=14)
    n1, w1_sp, s1_sp = validate_pair(m1, w1_key, s1_key)
    n14, w14_sp, s14_sp = validate_pair(m14, w14_key, s14_key)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_name(output_path.name + ".tmp")
    t0 = time.monotonic()
    with tmp_path.open("wb", buffering=16 * 1024 * 1024) as out_f:
        out_f.write(build_header(n1, n14))
        stream_pack_layer(l01_shard, b1, n1, w1_sp, s1_sp, out_f, chunk_rows=chunk_rows, label="L01", verbose=verbose)
        stream_pack_layer(l14_shard, b14, n14, w14_sp, s14_sp, out_f, chunk_rows=chunk_rows, label="L14", verbose=verbose)
        out_f.flush()
    os.replace(tmp_path, output_path)

    expected_size = HEADER_BYTES + (n1 + n14) * ROW_BYTES
    actual_size = output_path.stat().st_size
    if actual_size != expected_size:
        raise IOError(f"Output size mismatch: {actual_size} != {expected_size}")

    if verify_samples > 0:
        verify_packed_samples(
            output_path, l01_shard, b1, n1, w1_sp, s1_sp, l14_shard, b14, n14, w14_sp, s14_sp,
            n_samples=verify_samples,
        )

    elapsed = time.monotonic() - t0
    return {
        "output": str(output_path),
        "n_rows_l01": n1,
        "n_rows_l14": n14,
        "n_rows_total": n1 + n14,
        "row_bytes": ROW_BYTES,
        "table_offset": HEADER_BYTES,
        "file_bytes": actual_size,
        "elapsed_sec": round(elapsed, 3),
        "verified_samples": verify_samples,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="1-pass streaming MXFP8 Engram packer for ArcHitecture-X")
    ap.add_argument("--input-dir", help="Directory containing model-00047/00048-of-00048.safetensors")
    ap.add_argument("--l01-shard", help="Explicit path to L01 safetensors shard")
    ap.add_argument("--l14-shard", help="Explicit path to L14 safetensors shard")
    ap.add_argument("--output", required=True, help="Output packed engram_mxfp8.bin path")
    ap.add_argument("--chunk-mib", type=int, default=64, help="Weight read chunk size in MiB (default: 64)")
    ap.add_argument("--verify-samples", type=int, default=16, help="Random row verification count (default: 16)")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    if args.input_dir:
        base = Path(args.input_dir)
        l01 = Path(args.l01_shard) if args.l01_shard else (base / "model-00047-of-00048.safetensors")
        l14 = Path(args.l14_shard) if args.l14_shard else (base / "model-00048-of-00048.safetensors")
    else:
        if not args.l01_shard or not args.l14_shard:
            ap.error("Specify either --input-dir or both --l01-shard and --l14-shard")
        l01 = Path(args.l01_shard)
        l14 = Path(args.l14_shard)

    chunk_rows = max(1, (max(1, args.chunk_mib) * 1024 * 1024) // DIM)
    summary = pack_engram_mxfp8(
        l01, l14, Path(args.output), chunk_rows=chunk_rows, verify_samples=args.verify_samples, verbose=not args.quiet
    )
    if not args.quiet:
        print("[ds4-mxfp8-pack] DONE:", json.dumps(summary), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
