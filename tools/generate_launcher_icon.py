#!/usr/bin/env python3
# Origin: own (ArcHitecture)
# SPDX-License-Identifier: MIT
"""Zero-dependency Win32 multi-size .ico generator for ArcHitecture Launcher.

Renders the official ArcHitecture v3 icon design (Arc Pro B70 Indigo Shadow -
Inner Slash Edition) purely with the Python 3 standard library (`math`, `struct`,
`zlib`) using 4x4 supersampled anti-aliasing (SSAA) into a deterministic 32-bit RGBA
PNG-in-ICO container with four sizes:
  - 16x16  (compact favicon geometry for title bar / task manager)
  - 32x32  (compact geometry tuned for Windows 11 taskbar)
  - 48x48  (full 6-layer icon_master geometry for desktop / Alt+Tab)
  - 256x256 (full 6-layer icon_master geometry for high-DPI / extra-large)

Usage:
  python tools/generate_launcher_icon.py
  python tools/generate_launcher_icon.py --check
  python tools/generate_launcher_icon.py --dump-png-dir tmp_preview
"""
from __future__ import annotations

import argparse
import hashlib
import math
import pathlib
import struct
import zlib

INV_SQRT2 = 1.0 / math.sqrt(2.0)


def _clamp(v: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return lo if v < lo else (hi if v > hi else v)


def _hex_rgba(hx: str, alpha: float = 1.0) -> tuple[float, float, float, float]:
    hx = hx.lstrip("#")
    return (
        int(hx[0:2], 16) / 255.0,
        int(hx[2:4], 16) / 255.0,
        int(hx[4:6], 16) / 255.0,
        alpha,
    )


def _lerp_stops(t: float, stops: list[tuple[float, tuple[float, float, float, float]]]) -> tuple[float, float, float, float]:
    t = _clamp(t, 0.0, 1.0)
    if t <= stops[0][0]:
        return stops[0][1]
    for i in range(len(stops) - 1):
        t0, c0 = stops[i]
        t1, c1 = stops[i + 1]
        if t <= t1:
            u = 0.0 if t1 <= t0 else (t - t0) / (t1 - t0)
            return (
                c0[0] + (c1[0] - c0[0]) * u,
                c0[1] + (c1[1] - c0[1]) * u,
                c0[2] + (c1[2] - c0[2]) * u,
                c0[3] + (c1[3] - c0[3]) * u,
            )
    return stops[-1][1]


def _lin_grad(
    x: float, y: float, x1: float, y1: float, x2: float, y2: float,
    stops: list[tuple[float, tuple[float, float, float, float]]],
) -> tuple[float, float, float, float]:
    dx = x2 - x1
    dy = y2 - y1
    denom = dx * dx + dy * dy
    t = 0.0 if denom <= 0.0 else ((x - x1) * dx + (y - y1) * dy) / denom
    return _lerp_stops(t, stops)


def _over(
    dst: tuple[float, float, float, float],
    src: tuple[float, float, float, float],
) -> tuple[float, float, float, float]:
    sa = src[3]
    if sa <= 0.0:
        return dst
    if sa >= 1.0:
        return src
    da = dst[3]
    oa = sa + da * (1.0 - sa)
    if oa <= 1e-9:
        return (0.0, 0.0, 0.0, 0.0)
    inv = 1.0 / oa
    return (
        (src[0] * sa + dst[0] * da * (1.0 - sa)) * inv,
        (src[1] * sa + dst[1] * da * (1.0 - sa)) * inv,
        (src[2] * sa + dst[2] * da * (1.0 - sa)) * inv,
        oa,
    )


def _sd_rounded_rect(x: float, y: float, rx0: float, ry0: float, w: float, h: float, r: float) -> float:
    cx = rx0 + w * 0.5
    cy = ry0 + h * 0.5
    qx = abs(x - cx) - (w * 0.5 - r)
    qy = abs(y - cy) - (h * 0.5 - r)
    return math.hypot(max(qx, 0.0), max(qy, 0.0)) + min(max(qx, qy), 0.0) - r


def _in_poly(x: float, y: float, pts: list[tuple[float, float]]) -> bool:
    inside = False
    n = len(pts)
    j = n - 1
    for i in range(n):
        xi, yi = pts[i]
        xj, yj = pts[j]
        if ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / (yj - yi) + xi):
            inside = not inside
        j = i
    return inside


# --- Full 256x256 Master Palette & Geometry (v3/icon_master.svg) ---
_M_TILE_STOPS = [(0.0, _hex_rgba("#1E232C")), (0.5, _hex_rgba("#12151C")), (1.0, _hex_rgba("#090B10"))]
_M_RIM_STOPS = [(0.0, _hex_rgba("#64748B", 0.55)), (0.55, _hex_rgba("#1E293B", 0.45)), (1.0, _hex_rgba("#3B1D8C", 0.30))]
_M_GLOW_STOPS = [(0.0, _hex_rgba("#00D4FF", 0.18)), (0.55, _hex_rgba("#0068B5", 0.08)), (1.0, _hex_rgba("#090B10", 0.0))]
_M_RING_BACK_STOPS = [(0.0, _hex_rgba("#0284C7", 0.88)), (0.55, _hex_rgba("#005A9E", 0.88)), (1.0, _hex_rgba("#3B1D8C", 0.88))]
_M_RING_FRONT_STOPS = [
    (0.00, _hex_rgba("#38BDF8")),
    (0.32, _hex_rgba("#0078D4")),
    (0.68, _hex_rgba("#005A9E")),
    (0.86, _hex_rgba("#3B1D8C")),
    (1.00, _hex_rgba("#5B21B6")),
]
_M_WEDGE_TOP_STOPS = [(0.0, _hex_rgba("#005A9E")), (0.48, _hex_rgba("#0078D4")), (1.0, _hex_rgba("#38BDF8"))]
_M_WEDGE_BOT_STOPS = [
    (0.00, _hex_rgba("#0EA5E9")),
    (0.45, _hex_rgba("#0068B5")),
    (0.82, _hex_rgba("#2E2A8A")),
    (1.00, _hex_rgba("#4C1D95")),
]
_M_TAIL_BOT_STOPS = [(0.0, _hex_rgba("#3B1D8C")), (1.0, _hex_rgba("#5B21B6"))]
_M_SLASH_STOPS = [
    (0.00, _hex_rgba("#00C7FD", 0.88)),
    (0.35, _hex_rgba("#67E8F9", 1.00)),
    (0.50, _hex_rgba("#FFFFFF", 1.00)),
    (0.68, _hex_rgba("#38BDF8", 1.00)),
    (1.00, _hex_rgba("#00E5FF", 0.92)),
]

_M_POLY_WEDGE_TOP = [(192.0, 58.0), (94.0, 96.0), (82.0, 126.0), (102.0, 142.0), (118.0, 116.0), (156.0, 90.0)]
_M_POLY_WEDGE_TOP_HI = [(192.0, 58.0), (94.0, 96.0), (104.0, 104.0), (166.0, 78.0)]
_M_POLY_WEDGE_TOP_SH = [(94.0, 96.0), (82.0, 126.0), (102.0, 142.0), (108.0, 132.0), (95.0, 121.0), (104.0, 104.0)]
_M_POLY_WEDGE_BOT = [(198.0, 64.0), (160.0, 162.0), (130.0, 174.0), (114.0, 154.0), (140.0, 138.0), (166.0, 100.0)]
_M_POLY_WEDGE_BOT_HI = [(198.0, 64.0), (166.0, 100.0), (156.0, 112.0), (184.0, 78.0)]
_M_POLY_WEDGE_BOT_SH = [(160.0, 162.0), (130.0, 174.0), (114.0, 154.0), (124.0, 148.0), (135.0, 161.0), (152.0, 152.0)]
_M_POLY_TAIL_TOP = [(74.0, 150.0), (54.0, 192.0), (88.0, 164.0)]
_M_POLY_TAIL_BOT = [(106.0, 182.0), (64.0, 202.0), (92.0, 168.0)]
_M_POLY_SLASH_AURA = [(50.0, 206.0), (123.0, 123.0), (206.0, 50.0), (133.0, 133.0)]
_M_POLY_SLASH_MAIN = [(54.0, 202.0), (125.0, 125.0), (202.0, 54.0), (131.0, 131.0)]
_M_POLY_SLASH_CORE = [(68.0, 188.0), (126.5, 126.5), (188.0, 68.0), (129.5, 129.5)]

_C_WEDGE_TOP_HI = _hex_rgba("#BAE6FD", 0.28)
_C_WEDGE_TOP_SH = _hex_rgba("#0C4A6E", 0.42)
_C_WEDGE_BOT_HI = _hex_rgba("#7DD3FC", 0.25)
_C_WEDGE_BOT_SH = _hex_rgba("#3B1D8C", 0.62)
_C_TAIL_TOP = _hex_rgba("#0068B5", 1.0)
_C_FRONT_SPEC = _hex_rgba("#7DD3FC", 0.32)
_C_FRONT_VIO = _hex_rgba("#7C3AED", 0.38)
_C_RING_OCCLUDE = _hex_rgba("#090B10", 0.55)
_C_RING_CYAN_BOUNCE = _hex_rgba("#67E8F9", 0.45)
_C_SLASH_AURA = _hex_rgba("#00D4FF", 0.36)
_C_SLASH_CORE = _hex_rgba("#FFFFFF", 0.92)


def _sample_master(x: float, y: float, rim_half_w: float, occ_half_w: float) -> tuple[float, float, float, float]:
    # Layer 1: Matte-Black Rounded-Square Tile
    if _sd_rounded_rect(x, y, 12.0, 12.0, 232.0, 232.0, 48.0) > 0.0:
        return (0.0, 0.0, 0.0, 0.0)
    col = _lin_grad(x, y, 12.0, 12.0, 244.0, 244.0, _M_TILE_STOPS)

    sd_rim = abs(_sd_rounded_rect(x, y, 13.5, 13.5, 229.0, 229.0, 46.5))
    if sd_rim <= rim_half_w:
        col = _over(col, _lin_grad(x, y, 12.0, 12.0, 244.0, 244.0, _M_RIM_STOPS))

    # Layer 2: Ambient Compute Glow
    dx = x - 128.0
    dy = y - 128.0
    r2 = dx * dx + dy * dy
    if r2 < 78.0 * 78.0:
        col = _over(col, _lerp_stops(math.sqrt(r2) / 78.0, _M_GLOW_STOPS))

    # Rotated +45 deg orbital ring coordinates (u: -88..+88, v: -44 back .. +44 front)
    u = (dx + dy) * INV_SQRT2
    v = (dy - dx) * INV_SQRT2

    # Layer 3: Back Half of Tilted Orbital Arc Ring (v <= 0)
    if v <= 0.0:
        if (u / 88.0) ** 2 + (v / 44.0) ** 2 <= 1.0 and (u / 73.0) ** 2 + (v / 33.0) ** 2 >= 1.0:
            col = _over(col, _lin_grad(x, y, 72.0, 68.0, 188.0, 184.0, _M_RING_BACK_STOPS))

    # Layer 4: Central Split Architectural Wedge & Tail Fins
    if _in_poly(x, y, _M_POLY_WEDGE_TOP):
        col = _over(col, _lin_grad(x, y, 82.0, 128.0, 192.0, 58.0, _M_WEDGE_TOP_STOPS))
        if _in_poly(x, y, _M_POLY_WEDGE_TOP_HI):
            col = _over(col, _C_WEDGE_TOP_HI)
        if _in_poly(x, y, _M_POLY_WEDGE_TOP_SH):
            col = _over(col, _C_WEDGE_TOP_SH)

    if _in_poly(x, y, _M_POLY_WEDGE_BOT):
        col = _over(col, _lin_grad(x, y, 198.0, 64.0, 130.0, 174.0, _M_WEDGE_BOT_STOPS))
        if _in_poly(x, y, _M_POLY_WEDGE_BOT_HI):
            col = _over(col, _C_WEDGE_BOT_HI)
        if _in_poly(x, y, _M_POLY_WEDGE_BOT_SH):
            col = _over(col, _C_WEDGE_BOT_SH)

    if _in_poly(x, y, _M_POLY_TAIL_TOP):
        col = _over(col, _C_TAIL_TOP)
    if _in_poly(x, y, _M_POLY_TAIL_BOT):
        col = _over(col, _lin_grad(x, y, 92.0, 168.0, 64.0, 202.0, _M_TAIL_BOT_STOPS))

    # Layer 5: Diagonal Electric Cyan Energy Core Slash (Passes Inside / Behind Front Orbital Ring)
    if _in_poly(x, y, _M_POLY_SLASH_AURA):
        col = _over(col, _C_SLASH_AURA)
    if _in_poly(x, y, _M_POLY_SLASH_MAIN):
        col = _over(col, _lin_grad(x, y, 50.0, 206.0, 206.0, 50.0, _M_SLASH_STOPS))
    if _in_poly(x, y, _M_POLY_SLASH_CORE):
        col = _over(col, _C_SLASH_CORE)

    # Layer 6: Front Half of Tilted Orbital Arc Ring (v >= 0, Cleanly Overlaps in Front of Slash)
    in_front_ring = (
        v >= 0.0
        and (u / 88.0) ** 2 + (v / 44.0) ** 2 <= 1.0
        and (u / 71.0) ** 2 + (v / 30.0) ** 2 >= 1.0
    )
    if not in_front_ring and v >= -occ_half_w:
        a_out = 88.0 + occ_half_w
        b_out = 44.0 + occ_half_w
        a_in = 71.0 - occ_half_w
        b_in = 30.0 - occ_half_w
        if (u / a_out) ** 2 + (v / b_out) ** 2 <= 1.0 and (u / a_in) ** 2 + (v / b_in) ** 2 >= 1.0:
            col = _over(col, _C_RING_OCCLUDE)
    if in_front_ring:
        col = _over(col, _lerp_stops((u + 88.0) / 176.0, _M_RING_FRONT_STOPS))
        # Upper-left specular catchlight on front arc
        if u <= -16.0 and (u / 86.0) ** 2 + (v / 42.0) ** 2 <= 1.0 and (u / 79.0) ** 2 + (v / 36.0) ** 2 >= 1.0:
            col = _over(col, _C_FRONT_SPEC)
        # Subtle cyan rim-light bounce where inner slash passes behind front ring
        if -14.0 <= u <= 14.0 and (u / 74.0) ** 2 + (v / 33.0) ** 2 <= 1.0:
            col = _over(col, _C_RING_CYAN_BOUNCE)
        # Lower-right subtle indigo-violet edge reflection
        if u >= 24.0 and (u / 86.0) ** 2 + (v / 42.0) ** 2 <= 1.0 and (u / 76.0) ** 2 + (v / 34.0) ** 2 >= 1.0:
            col = _over(col, _C_FRONT_VIO)

    return col


# --- Compact 64x64 Geometry (v3/favicon.svg for 16x16 & 32x32) ---
_F_BG_STOPS = [(0.0, _hex_rgba("#1E232C")), (1.0, _hex_rgba("#090B10"))]
_F_RIM_COL = _hex_rgba("#475569", 0.45)
_F_RING_BACK_COL = _hex_rgba("#005A9E", 0.88)
_F_RING_FRONT_STOPS = [
    (0.00, _hex_rgba("#38BDF8")),
    (0.52, _hex_rgba("#0078D4")),
    (0.82, _hex_rgba("#3B1D8C")),
    (1.00, _hex_rgba("#6D28D9")),
]
_F_WEDGE_TOP_STOPS = [(0.0, _hex_rgba("#0068B5")), (1.0, _hex_rgba("#38BDF8"))]
_F_WEDGE_BOT_STOPS = [(0.0, _hex_rgba("#0EA5E9")), (0.65, _hex_rgba("#0068B5")), (1.0, _hex_rgba("#4C1D95"))]
_F_SLASH_STOPS = [(0.0, _hex_rgba("#00D4FF")), (0.5, _hex_rgba("#FFFFFF")), (1.0, _hex_rgba("#00E5FF"))]

_F_POLY_WEDGE_TOP = [(50.0, 12.0), (22.0, 22.0), (18.0, 32.0), (25.0, 36.0), (30.0, 28.0), (40.0, 22.0)]
_F_POLY_WEDGE_BOT = [(52.0, 14.0), (42.0, 42.0), (32.0, 46.0), (28.0, 39.0), (36.0, 34.0), (42.0, 24.0)]
_F_POLY_SLASH = [(10.0, 54.0), (29.5, 29.5), (54.0, 10.0), (34.5, 34.5)]


def _sample_compact(x: float, y: float) -> tuple[float, float, float, float]:
    sd_tile = _sd_rounded_rect(x, y, 2.0, 2.0, 60.0, 60.0, 14.0)
    if sd_tile > 1.0:
        return (0.0, 0.0, 0.0, 0.0)
    col = (0.0, 0.0, 0.0, 0.0)
    if sd_tile <= 0.0:
        col = _lin_grad(x, y, 2.0, 2.0, 62.0, 62.0, _F_BG_STOPS)
    if abs(sd_tile) <= 1.0:
        col = _over(col, _F_RIM_COL)

    dx = x - 32.0
    dy = y - 32.0
    u = (dx + dy) * INV_SQRT2
    v = (dy - dx) * INV_SQRT2

    # Back Orbital Arc
    if v <= 0.0:
        if (u / 24.0) ** 2 + (v / 12.5) ** 2 <= 1.0 and (u / 18.0) ** 2 + (v / 8.0) ** 2 >= 1.0:
            col = _over(col, _F_RING_BACK_COL)

    # Bold Split Wedge
    if _in_poly(x, y, _F_POLY_WEDGE_TOP):
        col = _over(col, _lin_grad(x, y, 18.0, 34.0, 50.0, 12.0, _F_WEDGE_TOP_STOPS))
    if _in_poly(x, y, _F_POLY_WEDGE_BOT):
        col = _over(col, _lin_grad(x, y, 52.0, 14.0, 30.0, 46.0, _F_WEDGE_BOT_STOPS))

    # High-Contrast Diagonal Electric Cyan Core Slash (Passes Behind Front Arc)
    if _in_poly(x, y, _F_POLY_SLASH):
        col = _over(col, _lin_grad(x, y, 10.0, 54.0, 54.0, 10.0, _F_SLASH_STOPS))

    # Front Orbital Arc (Cleanly Overlaps Slash)
    if v >= 0.0:
        if (u / 24.0) ** 2 + (v / 12.5) ** 2 <= 1.0 and (u / 18.0) ** 2 + (v / 7.5) ** 2 >= 1.0:
            col = _over(col, _lerp_stops((u + 24.0) / 48.0, _F_RING_FRONT_STOPS))

    return col


def _encode_png_rgba(size: int, rgba: bytes) -> bytes:
    stride = size * 4
    raw = bytearray((stride + 1) * size)
    for y in range(size):
        raw[y * (stride + 1)] = 0  # filter type 0 (None)
        src_off = y * stride
        dst_off = y * (stride + 1) + 1
        raw[dst_off : dst_off + stride] = rgba[src_off : src_off + stride]

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", size, size, 8, 6, 0, 0, 0)
    idat = zlib.compress(bytes(raw), level=9)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", idat) + chunk(b"IEND", b"")


def render_png(size: int, ssaa: int = 4) -> bytes:
    """Render a square RGBA PNG at `size` x `size` using `ssaa`x`ssaa` supersampling."""
    compact = size <= 32
    domain = 64.0 if compact else 256.0
    scale = domain / float(size)
    # Keep minimum 1.0px rim stroke and >= 1.0px occlusion stroke on 48x48
    rim_half_w = max(1.25, 0.5 * scale)
    occ_half_w = max(1.75, 0.5 * scale)
    offsets = [(k + 0.5) / ssaa for k in range(ssaa)]
    inv_n = 1.0 / float(ssaa * ssaa)
    out = bytearray(size * size * 4)
    idx = 0
    for py in range(size):
        for px in range(size):
            ar = ag = ab = aa = 0.0
            for oy in offsets:
                sy = (py + oy) * scale
                for ox in offsets:
                    sx = (px + ox) * scale
                    r, g, b, a = _sample_compact(sx, sy) if compact else _sample_master(sx, sy, rim_half_w, occ_half_w)
                    ar += r * a
                    ag += g * a
                    ab += b * a
                    aa += a
            aa *= inv_n
            if aa > 1e-6:
                inv_a = inv_n / aa
                out[idx] = int(_clamp(ar * inv_a) * 255.0 + 0.5)
                out[idx + 1] = int(_clamp(ag * inv_a) * 255.0 + 0.5)
                out[idx + 2] = int(_clamp(ab * inv_a) * 255.0 + 0.5)
                out[idx + 3] = int(_clamp(aa) * 255.0 + 0.5)
            idx += 4
    return _encode_png_rgba(size, bytes(out))


def build_ico(sizes: tuple[int, ...] = (16, 32, 48, 256)) -> tuple[bytes, dict[int, bytes]]:
    pngs = {s: render_png(s, ssaa=4) for s in sizes}
    header = struct.pack("<HHH", 0, 1, len(sizes))
    offset = 6 + 16 * len(sizes)
    entries = bytearray()
    payload = bytearray()
    for s in sizes:
        data = pngs[s]
        dim = 0 if s >= 256 else s
        entries += struct.pack("<BBBBHHII", dim, dim, 0, 0, 1, 32, len(data), offset)
        payload += data
        offset += len(data)
    return header + bytes(entries) + bytes(payload), pngs


def _parse_png_rgba_scanlines(png_bytes: bytes, expected_size: int) -> bytes:
    """Validate PNG signature, chunk CRCs, IHDR/IEND and return decompressed RGBA scanlines."""
    if len(png_bytes) < 8 or png_bytes[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("invalid PNG signature")
    pos = 8
    seen_ihdr = False
    seen_iend = False
    idat_parts: list[bytes] = []
    while pos < len(png_bytes):
        if seen_iend:
            raise ValueError("trailing bytes after IEND")
        if pos + 12 > len(png_bytes):
            raise ValueError("truncated PNG chunk header")
        length = struct.unpack_from(">I", png_bytes, pos)[0]
        tag = png_bytes[pos + 4 : pos + 8]
        data_start = pos + 8
        data_end = data_start + length
        if data_end + 4 > len(png_bytes):
            raise ValueError(f"truncated PNG chunk {tag!r}")
        data = png_bytes[data_start:data_end]
        crc_actual = struct.unpack_from(">I", png_bytes, data_end)[0]
        crc_expect = zlib.crc32(tag + data) & 0xFFFFFFFF
        if crc_actual != crc_expect:
            raise ValueError(f"CRC mismatch in PNG chunk {tag!r}")
        if not seen_ihdr:
            if tag != b"IHDR" or length != 13:
                raise ValueError("first PNG chunk must be 13-byte IHDR")
            pw, ph, bit_depth, color_type, comp, filt, interlace = struct.unpack(">IIBBBBB", data)
            if (pw, ph, bit_depth, color_type, comp, filt, interlace) != (expected_size, expected_size, 8, 6, 0, 0, 0):
                raise ValueError(
                    f"unexpected IHDR {(pw, ph, bit_depth, color_type, comp, filt, interlace)} for {expected_size}x{expected_size}"
                )
            seen_ihdr = True
        elif tag == b"IDAT":
            idat_parts.append(data)
        elif tag == b"IEND":
            if length != 0:
                raise ValueError("non-empty IEND chunk")
            seen_iend = True
        pos = data_end + 4
    if not seen_ihdr or not seen_iend or not idat_parts:
        raise ValueError("incomplete PNG (missing IHDR, IDAT, or IEND)")
    raw = zlib.decompress(b"".join(idat_parts))
    expected_raw_len = (expected_size * 4 + 1) * expected_size
    if len(raw) != expected_raw_len:
        raise ValueError(f"unexpected scanline length {len(raw)} != {expected_raw_len}")
    return raw


def verify_ico_bytes(
    cur: bytes,
    expected_ico: bytes,
    expected_pngs: dict[int, bytes],
    sizes: tuple[int, ...] = (16, 32, 48, 256),
) -> tuple[bool, str]:
    """Verify ICO matches deterministic output (exact bytes, or zlib-independent pixel-exact PNG frames)."""
    if cur == expected_ico:
        return True, "exact"
    header_end = 6 + 16 * len(sizes)
    if len(cur) < header_end:
        return False, f"truncated ICO ({len(cur)} B < {header_end} B)"
    reserved, ico_type, count = struct.unpack_from("<HHH", cur, 0)
    if (reserved, ico_type, count) != (0, 1, len(sizes)):
        return False, f"invalid ICO header reserved={reserved} type={ico_type} count={count}"
    spans: list[tuple[int, int, int]] = []
    for i, s in enumerate(sizes):
        w, h, colors, res_e, planes, bpp, size_bytes, offset = struct.unpack_from("<BBBBHHII", cur, 6 + 16 * i)
        exp_dim = 0 if s >= 256 else s
        if (w, h, colors, res_e, planes, bpp) != (exp_dim, exp_dim, 0, 0, 1, 32):
            return False, f"directory entry {i} ({s}x{s}) header mismatch: {(w, h, colors, res_e, planes, bpp)}"
        if size_bytes == 0 or offset < header_end or offset + size_bytes > len(cur):
            return False, f"directory entry {i} ({s}x{s}) out of bounds: offset={offset} size={size_bytes}"
        spans.append((offset, offset + size_bytes, s))
    sorted_spans = sorted(spans)
    for (a0, a1, s0), (b0, b1, s1) in zip(sorted_spans, sorted_spans[1:]):
        if a1 > b0:
            return False, f"overlapping ICO payloads between {s0}x{s0} and {s1}x{s1}"
    for offset, end, s in spans:
        try:
            actual_raw = _parse_png_rgba_scanlines(cur[offset:end], s)
            expect_raw = _parse_png_rgba_scanlines(expected_pngs[s], s)
        except (ValueError, zlib.error) as exc:
            return False, f"frame {s}x{s} invalid PNG: {exc}"
        if actual_raw != expect_raw:
            return False, f"frame {s}x{s} RGBA scanlines differ from deterministic render"
    return True, "pixels-exact"


def main(argv: list[str] | None = None) -> int:
    repo = pathlib.Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser(description="Generate Win32 multi-size .ico for architec-launcher.exe")
    ap.add_argument("--out", default=str(repo / "own/launcher/architec_launcher.ico"))
    ap.add_argument("--check", action="store_true", help="Verify existing .ico matches deterministic output")
    ap.add_argument("--dump-png-dir", default="", help="Optional directory to write rendered PNG previews")
    args = ap.parse_args(argv)

    sizes = (16, 32, 48, 256)
    ico_bytes, pngs = build_ico(sizes)
    sha = hashlib.sha256(ico_bytes).hexdigest()

    if args.dump_png_dir:
        d = pathlib.Path(args.dump_png_dir)
        d.mkdir(parents=True, exist_ok=True)
        for s, data in pngs.items():
            (d / f"icon_{s}.png").write_bytes(data)

    out_p = pathlib.Path(args.out)
    if args.check:
        if not out_p.is_file():
            print(f"FAIL: {out_p} missing")
            return 1
        cur = out_p.read_bytes()
        ok, mode = verify_ico_bytes(cur, ico_bytes, pngs, sizes)
        cur_sha = hashlib.sha256(cur).hexdigest()
        if not ok:
            print(f"FAIL: {out_p} check failed ({mode}; actual={cur_sha[:12]} expected={sha[:12]})")
            return 1
        print(f"ICON CHECK OK: {out_p.name} ({len(cur)} B, sha256={cur_sha[:12]}, match={mode})")
        return 0

    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_bytes(ico_bytes)
    print(f"GENERATED {out_p} ({len(ico_bytes)} B, sha256={sha[:12]}) sizes={list(pngs.keys())}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
