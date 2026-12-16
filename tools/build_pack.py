# Origin: own (ArcHitecture)
# SPDX-License-Identifier: MIT
"""Build an ArcHitecture `pack/` from two or more GGUF shards, write an initial expert profile, and convert a BF16 mmproj.

Pure standard library (numpy is used for fast F32/Q8_0 -> BF16/F16/Q8_0 conversion when installed).

  build_pack.py pack   SHARD1 [SHARD2 ...] OUT_DIR  dense.bin, index.txt, experts.bin, native_experts.txt, tokenizer/
  build_pack.py profile OUT_FILE [--layers N] [--experts N] [--from-routing TRACE.bin ...] [--min-per-layer K]
  build_pack.py mmproj SRC_GGUF DST_GGUF            BF16 mmproj -> Q8_0 (2D linear weights) / F32 (the rest)

Formats written (see own/memory/weight_table_b70.hpp, own/weights/expert_layout_b70.hpp,
own/runtime/expert_profile_io.hpp):
  index.txt            19-column rows, header "# align 64 pool <bytes> tensors <n>"
  native_experts.txt   "# architec native experts v4|v5: ..." then one line per layer
  hadamard.txt         "# architec hadamard v1: ..." / "block B" / "signs W v..." / "layer L g u d" (only with prism.hadamard.*)
  profile              "STRP" | <5I version n_layers n_expert slots n_ranked | n_ranked x <2H | n_layers*n_expert x <i
"""
import argparse
import ctypes
import hashlib
import json
import math
import os
import re
import shutil
import struct
import sys
import time
from concurrent.futures import ThreadPoolExecutor

try:  # optional accelerator
    import numpy as _np
except ImportError:  # pragma: no cover - depends on environment
    _np = None

CHUNK = 4 << 20
DENSE_ALIGN = 64
DS4_ALIGN = 4096
HEAD_TAIL_BYTES = 1 << 20
GGUF_MAGIC = b"GGUF"

# ggml type -> (elements per block, bytes per block)
_GEOM = {
    0: (1, 4), 1: (1, 2), 2: (32, 18), 3: (32, 20), 6: (32, 22), 7: (32, 24), 8: (32, 34), 9: (32, 36),
    10: (256, 84), 11: (256, 110), 12: (256, 144), 13: (256, 176), 14: (256, 210), 15: (256, 292),
    16: (256, 66), 17: (256, 74), 18: (256, 98), 19: (256, 50), 20: (32, 18), 21: (256, 110), 22: (256, 82),
    23: (256, 136), 24: (1, 1), 25: (1, 2), 26: (1, 4), 27: (1, 8), 28: (1, 8), 29: (256, 56), 30: (1, 2),
    34: (256, 54), 35: (256, 66), 39: (32, 17), 42: (64, 18),
    143: (128, 28), 144: (128, 34), 145: (128, 26), 146: (128, 30),  # APR Trellis (PTQ1_0 / TQ2_T / TQK6 / TQK7)
}
T_F32, T_F16, T_Q8_0, T_BF16 = 0, 1, 8, 30
T_Q5_K, T_Q6_K = 13, 14
T_Q2_0 = 42


def block_geometry(t):
    """(elements per block, bytes per block) of a GGUF tensor type."""
    try:
        return _GEOM[int(t)]
    except KeyError:
        raise ValueError("unsupported GGUF tensor type %d" % t) from None


# ---------------------------------------------------------------- GGUF v3 reader
_SCALAR = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}


class Tensor:
    __slots__ = ("name", "dims", "type", "offset", "abs_off", "nbytes", "n_elems")

    def __init__(self, name, dims, ttype, offset):
        self.name, self.dims, self.type, self.offset = name, list(dims), ttype, offset
        self.abs_off = 0
        self.n_elems = 1
        for d in self.dims:
            self.n_elems *= d
        be, bb = block_geometry(ttype)
        if self.n_elems % be:
            raise ValueError("tensor %s: %d elements not a multiple of the block size %d" % (name, self.n_elems, be))
        self.nbytes = self.n_elems // be * bb


class Gguf:
    """A parsed GGUF v3 header: kv (key -> value), tensors, data_start, alignment, raw kv byte range."""

    def __init__(self, path):
        self.path = str(path)
        self.kv = {}
        self.kv_types = {}
        self.tensors = []
        with open(self.path, "rb", buffering=1 << 20) as f:
            if f.read(4) != GGUF_MAGIC:
                raise ValueError("%s: not a GGUF file" % self.path)
            self.version = self._u(f, "<I")
            if self.version != 3:
                raise ValueError("%s: GGUF version %d (only v3 is supported)" % (self.path, self.version))
            self.n_tensors = self._u(f, "<Q")
            self.n_kv = self._u(f, "<Q")
            self.kv_start = f.tell()
            for _ in range(self.n_kv):
                key = self._str(f)
                vt = self._u(f, "<I")
                self.kv[key] = self._value(f, vt)
                self.kv_types[key] = vt
            self.kv_end = f.tell()
            for _ in range(self.n_tensors):
                name = self._str(f)
                nd = self._u(f, "<I")
                dims = struct.unpack("<%dQ" % nd, f.read(8 * nd)) if nd else ()
                ttype = self._u(f, "<I")
                off = self._u(f, "<Q")
                self.tensors.append(Tensor(name, dims, ttype, off))
            self.info_end = f.tell()
        self.alignment = int(self.kv.get("general.alignment", 32)) or 32
        self.data_start = (self.info_end + self.alignment - 1) // self.alignment * self.alignment
        for t in self.tensors:
            t.abs_off = self.data_start + t.offset
        self.by_name = {t.name: t for t in self.tensors}

    @staticmethod
    def _u(f, fmt):
        n = struct.calcsize(fmt)
        b = f.read(n)
        if len(b) != n:
            raise ValueError("unexpected end of GGUF header")
        return struct.unpack(fmt, b)[0]

    def _str(self, f):
        n = self._u(f, "<Q")
        b = f.read(n)
        if len(b) != n:
            raise ValueError("unexpected end of GGUF header")
        return b.decode("utf-8", "replace")

    def _value(self, f, vt):
        if vt in _SCALAR:
            return self._u(f, _SCALAR[vt])
        if vt == 8:
            return self._str(f)
        if vt == 9:
            et = self._u(f, "<I")
            n = self._u(f, "<Q")
            if et in _SCALAR:
                fmt = _SCALAR[et]
                sz = struct.calcsize(fmt)
                raw = f.read(sz * n)
                if len(raw) != sz * n:
                    raise ValueError("unexpected end of GGUF header")
                return list(struct.unpack("<%d%s" % (n, fmt[1]), raw))
            return [self._value(f, et) for _ in range(n)]
        raise ValueError("unknown GGUF KV type %d" % vt)


def _copy_range(src, off, n, dst, h=None):
    """Copy n bytes at absolute offset `off` of open file `src` to `dst` in 4 MiB chunks."""
    src.seek(off)
    left = n
    while left > 0:
        b = src.read(min(CHUNK, left))
        if not b:
            raise IOError("short read while copying")
        dst.write(b)
        if h is not None:
            h.update(b)
        left -= len(b)


def _pad(dst, n, h=None):
    if n > 0:
        z = b"\0" * n
        dst.write(z)
        if h is not None:
            h.update(z)


def _sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(CHUNK), b""):
            h.update(b)
    return h.hexdigest()


# ---------------------------------------------------------------- pack
_EXPS_RE = re.compile(r"^blk\.(\d+)\.ffn_(gate|up|down)_exps\.weight$")


def _is_expert_or_ple(name):
    return _EXPS_RE.match(name) is not None or "per_layer_token_embd" in name


_BF16_REQUIRED_SUFFIXES = (
    ".ffn_gate_inp.weight",
    ".ffn_gate_inp_shexp.weight",
    ".hc_attn_inject.weight",
    ".hc_ffn_inject.weight",
    ".hc_attn_down.weight",
    ".hc_attn_up.weight",
    ".hc_ffn_down.weight",
    ".hc_ffn_up.weight",
    ".ssm_alpha.weight",
    ".ssm_beta.weight",
)
_BF16_REQUIRED_NAMES = frozenset({
    "output_hc_down.weight",
    "output_hc_up.weight",
    "blk.1.ple_value.weight",
})


def _dense_target_type(name, src_type):
    """Target on-disk dense.bin type for a non-expert tensor, or None when served via --native."""
    if name == "blk.1.ple_conv1d.weight" and src_type == T_F32:
        return T_F16, "f32_to_f16"
    if (src_type in (T_F32, T_Q8_0, T_Q6_K, T_Q5_K)
            and (name in _BF16_REQUIRED_NAMES or name.endswith(_BF16_REQUIRED_SUFFIXES))):
        return T_BF16, {T_F32: "f32_to_bf16", T_Q8_0: "q8_0_to_bf16",
                        T_Q6_K: "q6_k_to_bf16", T_Q5_K: "q5_k_to_bf16"}[src_type]
    if src_type in (T_F32, T_BF16, T_F16):
        return src_type, "copy"
    return None, "native"


def _f32_to_bf16_bytes(raw, n_elems):
    """IEEE-754 float32 -> bfloat16 (round-to-nearest-even)."""
    if _np is not None:
        u = _np.frombuffer(raw, dtype="<u4")
        # NaN payload preservation + RNE rounding for finite/inf values
        is_nan = (u & 0x7FFFFFFF) > 0x7F800000
        lsb = (u >> 16) & 1
        rounded = (u + 0x7FFF + lsb) >> 16
        nan_val = (u >> 16) | 0x0040
        out = _np.where(is_nan, nan_val, rounded).astype("<u2")
        return out.tobytes()
    out = bytearray(n_elems * 2)
    vals = struct.unpack("<%dI" % n_elems, raw)
    for i, u in enumerate(vals):
        if (u & 0x7FFFFFFF) > 0x7F800000:
            b16 = ((u >> 16) | 0x0040) & 0xFFFF
        else:
            b16 = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16) & 0xFFFF
        struct.pack_into("<H", out, i * 2, b16)
    return bytes(out)


def _f32_to_f16_bytes(raw, n_elems):
    """IEEE-754 float32 -> float16."""
    if _np is not None:
        x = _np.frombuffer(raw, dtype="<f4")
        return x.astype("<f2").tobytes()
    vals = struct.unpack("<%df" % n_elems, raw)
    out = bytearray(n_elems * 2)
    for i, v in enumerate(vals):
        if v > 65504.0:
            v = 65504.0
        elif v < -65504.0:
            v = -65504.0
        struct.pack_into("<e", out, i * 2, v)
    return bytes(out)


def _q8_0_to_bf16_bytes(raw, n_elems):
    """Dequantize Q8_0 (34 B / 32 elems: fp16 d + 32 x int8) -> float32 -> bfloat16 (RNE)."""
    if n_elems % 32 != 0:
        raise ValueError("Q8_0 element count %d not a multiple of 32" % n_elems)
    n_blk = n_elems // 32
    if _np is not None:
        buf = _np.frombuffer(raw, dtype=_np.uint8).reshape(n_blk, 34)
        d = buf[:, :2].copy().view("<f2").astype(_np.float32)  # (n_blk, 1)
        qs = buf[:, 2:].view(_np.int8).astype(_np.float32)     # (n_blk, 32)
        f32 = (qs * d).reshape(-1)
        return _f32_to_bf16_bytes(f32.tobytes(), n_elems)
    f32_buf = bytearray(n_elems * 4)
    pos = 0
    for b in range(n_blk):
        off = b * 34
        d = struct.unpack_from("<e", raw, off)[0]
        qs = struct.unpack_from("<32b", raw, off + 2)
        for q in qs:
            struct.pack_into("<f", f32_buf, pos, d * q)
            pos += 4
    return _f32_to_bf16_bytes(bytes(f32_buf), n_elems)


def _f32(x):
    """Round a Python float to the nearest float32 (mirrors a C `float` operation)."""
    return struct.unpack("<f", struct.pack("<f", x))[0]


def _scale_min_k4(j, q):
    """ggml get_scale_min_k4 (own/weights/dequant_b70.hpp)."""
    if j < 4:
        return q[j] & 63, q[j + 4] & 63
    return (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4), (q[j + 4] >> 4) | ((q[j] >> 6) << 4)


def _dequantize_q6_k_py(raw, n_elems):
    """Q6_K (210 B / 256 elems: ql[128], qh[64], scales[16] int8, fp16 d) -> float32 bytes; pure Python.

    Transcribed from dequantize_row_q6_K / own/weights/dequant_b70.hpp dequantize_q6_K.
    """
    if n_elems % 256:
        raise ValueError("Q6_K element count %d not a multiple of 256" % n_elems)
    out = []
    for b in range(n_elems // 256):
        blk = raw[b * 210:(b + 1) * 210]
        ql, qh = blk[:128], blk[128:192]
        sc = struct.unpack_from("<16b", blk, 192)
        d = struct.unpack_from("<e", blk, 208)[0]
        y = [0.0] * 256
        for half in range(2):
            o, qo, ho, so = half * 128, half * 64, half * 32, half * 8
            for l in range(32):
                is_ = l // 16
                q1 = ((ql[qo + l] & 0x0F) | (((qh[ho + l] >> 0) & 3) << 4)) - 32
                q2 = ((ql[qo + l + 32] & 0x0F) | (((qh[ho + l] >> 2) & 3) << 4)) - 32
                q3 = ((ql[qo + l] >> 4) | (((qh[ho + l] >> 4) & 3) << 4)) - 32
                q4 = ((ql[qo + l + 32] >> 4) | (((qh[ho + l] >> 6) & 3) << 4)) - 32
                y[o + l + 0] = _f32(_f32(d * sc[so + is_ + 0]) * q1)
                y[o + l + 32] = _f32(_f32(d * sc[so + is_ + 2]) * q2)
                y[o + l + 64] = _f32(_f32(d * sc[so + is_ + 4]) * q3)
                y[o + l + 96] = _f32(_f32(d * sc[so + is_ + 6]) * q4)
        out.extend(y)
    return struct.pack("<%df" % len(out), *out)


def _dequantize_q6_k_np(raw, n_elems):
    if n_elems % 256:
        raise ValueError("Q6_K element count %d not a multiple of 256" % n_elems)
    nb = n_elems // 256
    buf = _np.frombuffer(raw, dtype=_np.uint8).reshape(nb, 210)
    ql = buf[:, :128].reshape(nb, 2, 64)
    qh = buf[:, 128:192].reshape(nb, 2, 32)
    sc = buf[:, 192:208].copy().view(_np.int8).reshape(nb, 2, 8).astype(_np.float32)
    d = buf[:, 208:210].copy().view("<f2").astype(_np.float32).reshape(nb, 1, 1)
    lo, hi = ql[:, :, :32], ql[:, :, 32:]
    quad = []
    for qs, shift_h, nib in ((lo, 0, 0), (hi, 2, 0), (lo, 4, 4), (hi, 6, 4)):
        low = (qs & 0x0F) if nib == 0 else (qs >> 4)
        q = ((low.astype(_np.int16) | (((qh >> shift_h) & 3).astype(_np.int16) << 4)) - 32).astype(_np.float32)
        quad.append(q)
    y = _np.empty((nb, 2, 4, 32), dtype=_np.float32)
    for g in range(4):
        s = _np.repeat(sc[:, :, 2 * g:2 * g + 2], 16, axis=2)  # sc[is + 2g], is = l // 16
        y[:, :, g, :] = (d * s) * quad[g]
    return y.reshape(-1).astype("<f4").tobytes()


def _dequantize_q5_k_py(raw, n_elems):
    """Q5_K (176 B / 256 elems: fp16 d, fp16 dmin, scales[12], qh[32], qs[128]) -> float32 bytes; pure Python."""
    if n_elems % 256:
        raise ValueError("Q5_K element count %d not a multiple of 256" % n_elems)
    out = []
    for b in range(n_elems // 256):
        blk = raw[b * 176:(b + 1) * 176]
        d, dmin = struct.unpack_from("<2e", blk, 0)
        scales, qh, qs = blk[4:16], blk[16:48], blk[48:176]
        u1, u2 = 1, 2
        for c in range(4):
            sc, m = _scale_min_k4(2 * c, scales)
            d1, m1 = _f32(d * sc), _f32(dmin * m)
            sc, m = _scale_min_k4(2 * c + 1, scales)
            d2, m2 = _f32(d * sc), _f32(dmin * m)
            ql = qs[c * 32:(c + 1) * 32]
            out.extend(_f32(_f32(d1 * ((ql[l] & 0x0F) + (16 if qh[l] & u1 else 0))) - m1) for l in range(32))
            out.extend(_f32(_f32(d2 * ((ql[l] >> 4) + (16 if qh[l] & u2 else 0))) - m2) for l in range(32))
            u1 <<= 2
            u2 <<= 2
    return struct.pack("<%df" % len(out), *out)


def _dequantize_q5_k_np(raw, n_elems):
    if n_elems % 256:
        raise ValueError("Q5_K element count %d not a multiple of 256" % n_elems)
    nb = n_elems // 256
    buf = _np.frombuffer(raw, dtype=_np.uint8).reshape(nb, 176)
    d = buf[:, 0:2].copy().view("<f2").astype(_np.float32).reshape(nb, 1)
    dmin = buf[:, 2:4].copy().view("<f2").astype(_np.float32).reshape(nb, 1)
    s = buf[:, 4:16].astype(_np.int32)
    qh, qs = buf[:, 16:48], buf[:, 48:176]

    def scale_min(j):
        if j < 4:
            return s[:, j] & 63, s[:, j + 4] & 63
        return (s[:, j + 4] & 0x0F) | ((s[:, j - 4] >> 6) << 4), (s[:, j + 4] >> 4) | ((s[:, j] >> 6) << 4)

    y = _np.empty((nb, 4, 2, 32), dtype=_np.float32)
    for c in range(4):
        ql = qs[:, c * 32:(c + 1) * 32]
        for half, bit in ((0, 1 << (2 * c)), (1, 2 << (2 * c))):
            sc, m = scale_min(2 * c + half)
            dd = d * sc.astype(_np.float32).reshape(nb, 1)
            mm = dmin * m.astype(_np.float32).reshape(nb, 1)
            nib = (ql & 0x0F) if half == 0 else (ql >> 4)
            v = (nib.astype(_np.int16) + ((qh & bit) != 0).astype(_np.int16) * 16).astype(_np.float32)
            y[:, c, half, :] = dd * v - mm
    return y.reshape(-1).astype("<f4").tobytes()


def dequantize_q6_k(raw, n_elems):
    """Q6_K -> little-endian float32 bytes (numpy when installed, else pure Python; bit-identical)."""
    return (_dequantize_q6_k_np if _np is not None else _dequantize_q6_k_py)(raw, n_elems)


def dequantize_q5_k(raw, n_elems):
    """Q5_K -> little-endian float32 bytes (numpy when installed, else pure Python; bit-identical)."""
    return (_dequantize_q5_k_np if _np is not None else _dequantize_q5_k_py)(raw, n_elems)


def _to_bf16_bytes(raw, n_elems, src_type):
    """Any supported dense source type -> BF16 bytes."""
    if src_type == T_BF16:
        return bytes(raw)
    if src_type == T_F32:
        return _f32_to_bf16_bytes(raw, n_elems)
    if src_type == T_F16:
        f32 = (_np.frombuffer(raw, dtype="<f2").astype("<f4").tobytes() if _np is not None
               else struct.pack("<%df" % n_elems, *struct.unpack("<%de" % n_elems, raw)))
        return _f32_to_bf16_bytes(f32, n_elems)
    if src_type == T_Q8_0:
        return _q8_0_to_bf16_bytes(raw, n_elems)
    if src_type == T_Q6_K:
        return _f32_to_bf16_bytes(dequantize_q6_k(raw, n_elems), n_elems)
    if src_type == T_Q5_K:
        return _f32_to_bf16_bytes(dequantize_q5_k(raw, n_elems), n_elems)
    raise ValueError("cannot convert GGUF type %d to BF16" % src_type)


# ---- Qwen4-35B-A3B (ArcHitecture-F): MTP layer exclusion and offline expansion of fused tensors
_BLK_RE = re.compile(r"^blk\.(\d+)\.")
_FUSED_RE = re.compile(r"^(blk\.\d+)\.(hc_attn_down_inject|hc_ffn_down_inject|ssm_beta_alpha|attn_qkv_gate)\.weight$")
_FUSED_BF16 = frozenset({T_F32, T_BF16, T_F16, T_Q8_0, T_Q6_K, T_Q5_K})


def _kv_get(shards, key, default=None):
    for g in shards:
        if key in g.kv:
            return g.kv[key]
    return default


def body_layer_limit(shards):
    """Number of body layers (blk.0 .. blk.n-1) when the model carries MTP layers, else None (= every layer)."""
    nextn = _kv_get(shards, "qwen4exp.nextn_predict_layers")
    count = _kv_get(shards, "qwen4exp.block_count")
    if isinstance(nextn, int) and nextn > 0 and isinstance(count, int) and count > nextn:
        return count - nextn
    return None


def _is_mtp_tensor(name, limit):
    if limit is None:
        return False
    m = _BLK_RE.match(name)
    return m is not None and int(m.group(1)) >= limit


def _split_fused(t, shards, raw_reader):
    """Offline expansion of a fused Qwen4 tensor (llama.cpp qwen4exp.cpp create_merged order).

    Returns [(name, ne0, ne1, bf16_bytes_or_None, src_byte_off, src_bytes)]: bf16 bytes go to dense.bin; None = served
    natively by --native (src_byte_off/src_bytes = the slice of the source tensor, 0 copy), otherwise src_* are None.
    """
    m = _FUSED_RE.match(t.name)
    base, kind = m.group(1), m.group(2)
    if len(t.dims) != 2:
        raise ValueError("%s: expected a 2D tensor, got %s" % (t.name, t.dims))
    ne0, ne1 = t.dims
    if kind in ("hc_attn_down_inject", "hc_ffn_down_inject"):
        hc = int(_kv_get(shards, "qwen4exp.hyper_connection.count", 4))
        hc_lr = ne1 - hc
        if hc_lr <= 0:
            raise ValueError("%s: ne1 %d <= hyper_connection.count %d" % (t.name, ne1, hc))
        first, last = ("hc_attn_down", "hc_attn_inject") if kind == "hc_attn_down_inject" else ("hc_ffn_down", "hc_ffn_inject")
        parts = [(first, hc_lr), (last, hc)]
    elif kind == "ssm_beta_alpha":
        if ne1 % 2:
            raise ValueError("%s: ne1 %d is odd" % (t.name, ne1))
        parts = [("ssm_beta", ne1 // 2), ("ssm_alpha", ne1 // 2)]
    else:  # attn_qkv_gate: native byte-offset slices
        vd = _kv_get(shards, "qwen4exp.ssm.inner_size")
        if vd is None:
            vd = _kv_get(shards, "qwen4exp.ssm.state_size", 0) * _kv_get(shards, "qwen4exp.ssm.time_step_rank", 0)
        vd = int(vd)
        if vd <= 0 or vd >= ne1:
            raise ValueError("%s: cannot derive value_dim (%d) from ne1 %d" % (t.name, vd, ne1))
        be, bb = block_geometry(t.type)
        if ne0 % be:
            raise ValueError("%s: row length %d not a multiple of the block size %d" % (t.name, ne0, be))
        row_bytes = ne0 // be * bb
        cd = ne1 - vd
        return [("%s.attn_qkv.weight" % base, ne0, cd, None, 0, cd * row_bytes),
                ("%s.attn_gate.weight" % base, ne0, vd, None, cd * row_bytes, vd * row_bytes)]
    if t.type not in _FUSED_BF16:
        raise ValueError("%s: unsupported source type %d for BF16 expansion" % (t.name, t.type))
    bf = _to_bf16_bytes(raw_reader(), t.n_elems, t.type)
    out, row0 = [], 0
    for suffix, rows in parts:
        out.append(("%s.%s.weight" % (base, suffix), ne0, rows, bf[row0 * ne0 * 2:(row0 + rows) * ne0 * 2], None, None))
        row0 += rows
    return out


def _read_exact(src, off, n):
    src.seek(off)
    data = src.read(n)
    if len(data) != n:
        raise IOError("short read at offset %d (wanted %d, got %d)" % (off, n, len(data)))
    return data


def _write_dense(shards, out_dir):
    """dense.bin + index.txt; returns (rows, conversions, pool_bytes)."""
    rows, conv, seen = [], [], set()
    cur = 0
    limit = body_layer_limit(shards)
    dense_path = os.path.join(out_dir, "dense.bin")
    with open(dense_path, "wb") as dst:
        for g in shards:
            with open(g.path, "rb") as src:
                for t in g.tensors:
                    if _is_expert_or_ple(t.name) or t.name in seen or _is_mtp_tensor(t.name, limit):
                        continue
                    seen.add(t.name)
                    if _FUSED_RE.match(t.name):
                        for (n_, a0, a1, buf, so_, sb_) in _split_fused(
                                t, shards, lambda: _read_exact(src, t.abs_off, t.nbytes)):
                            if buf is None:
                                rows.append((n_, 0, 0, 0, cur, 0, a0, a1, 8, 32))
                                conv.append({"tensor": n_, "ggml_type": t.type, "index_kind": 0, "bytes": 0,
                                             "action": "native_split", "source_tensor": t.name,
                                             "source_byte_offset": so_, "source_bytes": sb_})
                            else:
                                _pad(dst, cur - dst.tell())
                                dst.write(buf)
                                rows.append((n_, 4, cur, len(buf), cur, len(buf), a0, a1, 0, 1))
                                conv.append({"tensor": n_, "ggml_type": t.type, "index_kind": 4, "bytes": len(buf),
                                             "action": "split_to_bf16", "source_tensor": t.name})
                                cur = (cur + len(buf) + DENSE_ALIGN - 1) // DENSE_ALIGN * DENSE_ALIGN
                        continue
                    ne0 = t.dims[0] if t.dims else 1
                    ne1 = 0
                    if len(t.dims) >= 2:
                        ne1 = 1
                        for d in t.dims[1:]:
                            ne1 *= d
                    target_type, action = _dense_target_type(t.name, t.type)
                    kind = {T_F32: 2, T_BF16: 4, T_F16: 5}.get(target_type)
                    if kind is not None:
                        _pad(dst, cur - dst.tell())
                        if action == "copy":
                            _copy_range(src, t.abs_off, t.nbytes, dst)
                            out_bytes = t.nbytes
                        elif action == "f32_to_f16":
                            buf = _f32_to_f16_bytes(_read_exact(src, t.abs_off, t.nbytes), t.n_elems)
                            dst.write(buf)
                            out_bytes = len(buf)
                        elif action == "f32_to_bf16":
                            buf = _f32_to_bf16_bytes(_read_exact(src, t.abs_off, t.nbytes), t.n_elems)
                            dst.write(buf)
                            out_bytes = len(buf)
                        elif action == "q8_0_to_bf16":
                            buf = _q8_0_to_bf16_bytes(_read_exact(src, t.abs_off, t.nbytes), t.n_elems)
                            dst.write(buf)
                            out_bytes = len(buf)
                        elif action in ("q6_k_to_bf16", "q5_k_to_bf16"):
                            buf = _to_bf16_bytes(_read_exact(src, t.abs_off, t.nbytes), t.n_elems, t.type)
                            dst.write(buf)
                            out_bytes = len(buf)
                        else:
                            raise AssertionError(action)
                        rows.append((t.name, kind, cur, out_bytes, cur, out_bytes, ne0, ne1, 0, 1))
                        conv.append({"tensor": t.name, "ggml_type": t.type, "index_kind": kind, "bytes": out_bytes,
                                     "action": action})
                        cur = (cur + out_bytes + DENSE_ALIGN - 1) // DENSE_ALIGN * DENSE_ALIGN
                    else:
                        rows.append((t.name, 0, 0, 0, cur, 0, ne0, ne1, 8, 32))
                        conv.append({"tensor": t.name, "ggml_type": t.type, "index_kind": 0, "bytes": 0,
                                     "action": "native"})
        _pad(dst, cur - dst.tell())
    with open(os.path.join(out_dir, "index.txt"), "w", newline="\n") as ix:
        ix.write("# architec pack index v3 -- generated by tools/build_pack.py (native experts) from %s\n"
                 % os.path.basename(shards[0].path))
        ix.write("# align %d pool %d tensors %d\n" % (DENSE_ALIGN, cur, len(rows)))
        for (name, kind, so, sb, do, db, ne0, ne1, cb, ge) in rows:
            ix.write("%s 0 %d %d %d %d %d %d %d %d 0 %d 0 0 0 0 0 0 0\n"
                     % (name, kind, so, sb, do, db, ne0, ne1, cb, ge))
    return rows, conv, cur


def _is_pow2(v):
    return isinstance(v, int) and v > 0 and v & (v - 1) == 0


def hadamard_spec(meta, layers, n_embd, n_ff):
    """prism.hadamard.* -> text of hadamard.txt, or None when the model has no prism.hadamard.version.

    `layers` is a list (index = layer) of (gate_type, up_type, down_type).  Raises ValueError for anything the engine
    cannot apply (a folded weight run unrotated computes plausible garbage).  Parser spec:
    own/kernels/hadamard_cpu_b70.hpp; validation follows ArcHitecture-engine-m2 tools/iq_pack.py hadamard_spec.
    """
    if "prism.hadamard.version" not in meta:
        return None
    if meta["prism.hadamard.version"] != 1:
        raise ValueError("unsupported prism.hadamard.version %r" % (meta["prism.hadamard.version"],))
    block = meta.get("prism.hadamard.block_size")
    if not _is_pow2(block) or not 2 <= block <= 4096:
        raise ValueError("invalid prism.hadamard.block_size %r (need a power of two in 2..4096)" % (block,))
    if meta.get("prism.hadamard.transform") != "normalized-sylvester-walsh-hadamard":
        raise ValueError("unsupported prism.hadamard.transform %r" % (meta.get("prism.hadamard.transform"),))
    if meta.get("prism.hadamard.axis") != "input-last-dimension":
        raise ValueError("unsupported prism.hadamard.axis %r" % (meta.get("prism.hadamard.axis"),))
    mode = meta.get("prism.hadamard.sign_mode")
    if mode not in ("identity", "explicit"):
        raise ValueError("unsupported prism.hadamard.sign_mode %r" % (mode,))
    inv = meta.get("prism.hadamard.inverse_weight_names")
    if inv:
        raise ValueError("prism.hadamard.inverse_weight_names (a rotated token embedding) is not supported: %s"
                         % ", ".join(str(x) for x in inv[:4]))
    names = meta.get("prism.hadamard.weight_names") or []
    if not names:
        raise ValueError("prism.hadamard.weight_names is empty")
    n_layers = len(layers)
    roles = [0] * n_layers
    for name in names:
        m = _EXPS_RE.match(str(name))
        if not m or int(m.group(1)) >= n_layers:
            raise ValueError("prism.hadamard folds %s; only blk.N.ffn_{gate,up,down}_exps.weight of the packed layers "
                             "can be rotated" % (name,))
        bit = {"gate": 1, "up": 2, "down": 4}[m.group(2)]
        li = int(m.group(1))
        if roles[li] & bit:
            raise ValueError("duplicate prism.hadamard weight %s" % (name,))
        roles[li] |= bit
    for li, r in enumerate(roles):
        if bool(r & 1) != bool(r & 2):
            raise ValueError("layer %d: prism.hadamard folds only one of gate/up (they share one input)" % li)
        gt, ut, dt = layers[li]
        if (r & 3 and T_Q2_0 in (gt, ut)) or (r & 4 and dt == T_Q2_0):
            raise ValueError("layer %d: a Hadamard-folded Q2_0 (42) expert cannot be rotated by the engine" % li)
    widths = {n_embd for r in roles if r & 3} | {n_ff for r in roles if r & 4}
    if any(w % block for w in widths):
        raise ValueError("prism.hadamard block %d does not divide the expert widths %s" % (block, sorted(widths)))
    lines = ["# architec hadamard v1: prism.hadamard (normalized-sylvester-walsh-hadamard, input-last-dimension, "
             "sign_mode %s)" % mode, "block %d" % block]
    if mode == "explicit":
        sw = meta.get("prism.hadamard.sign_widths") or []
        sv = meta.get("prism.hadamard.sign_values") or []
        if (not sw or not all(isinstance(w, int) and not isinstance(w, bool) for w in sw)
                or sum(sw) != len(sv) or any(w <= 0 or w % block for w in sw) or len(set(sw)) != len(sw)):
            raise ValueError("prism.hadamard sign_widths / sign_values are inconsistent")
        if any(v not in (1, -1) for v in sv):
            raise ValueError("prism.hadamard sign values must be +1/-1")
        at, table = 0, {}
        for w in sw:
            table[w] = [int(v) for v in sv[at:at + w]]
            at += w
        missing = sorted(widths - set(table))
        if missing:
            raise ValueError("prism.hadamard has no sign vector for width(s) %s" % missing)
        for w in sorted(table):
            lines.append("signs %d %s" % (w, " ".join(str(v) for v in table[w])))
    for li, r in enumerate(roles):
        if r:
            lines.append("layer %d %d %d %d" % (li, r & 1, (r >> 1) & 1, (r >> 2) & 1))
    return "\n".join(lines) + "\n"


def _write_experts(shards, out_dir):
    """experts.bin + native_experts.txt (+ hadamard.txt); returns the experts.bin.src.json dict."""
    found = {}  # (layer, role) -> (gguf, tensor)
    limit = body_layer_limit(shards)
    for g in shards:
        for t in g.tensors:
            m = _EXPS_RE.match(t.name)
            if m and _is_mtp_tensor(t.name, limit):
                continue
            if m and (int(m.group(1)), m.group(2)) not in found:
                found[(int(m.group(1)), m.group(2))] = (g, t)
    if not found:
        raise ValueError("no blk.N.ffn_{gate,up,down}_exps.weight tensors in the shards")
    n_layers = max(l for l, _ in found) + 1
    layers = []
    n_expert = None
    for l in range(n_layers):
        trio = []
        for role in ("gate", "up", "down"):
            if (l, role) not in found:
                raise ValueError("layer %d has no ffn_%s_exps.weight" % (l, role))
            g, t = found[(l, role)]
            if len(t.dims) != 3:
                raise ValueError("%s is not a 3D tensor" % t.name)
            if n_expert is None:
                n_expert = t.dims[2]
            elif t.dims[2] != n_expert:
                raise ValueError("%s: expert count %d != %d" % (t.name, t.dims[2], n_expert))
            trio.append((g, t, t.nbytes // n_expert))
        if trio[0][1].type != trio[1][1].type:
            raise ValueError("layer %d: gate and up types differ" % l)
        layers.append(trio)
    n_embd, n_ff = layers[0][0][1].dims[0], layers[0][0][1].dims[1]
    for l, trio in enumerate(layers):
        if trio[0][1].dims[:2] != [n_embd, n_ff]:
            raise ValueError("layer %d: expert widths %s differ from layer 0 (%d, %d)"
                             % (l, trio[0][1].dims[:2], n_embd, n_ff))
    # validate Hadamard before the (large) experts.bin copy starts
    had_text = hadamard_spec(shards[0].kv, [(x[0][1].type, x[1][1].type, x[2][1].type) for x in layers], n_embd, n_ff)
    version = 5 if had_text is not None else 4
    shard1 = os.path.basename(shards[0].path)
    exp_path = os.path.join(out_dir, "experts.bin")
    h = hashlib.sha256()
    lines = []
    offset = 0
    handles = {g.path: open(g.path, "rb") for g in shards}
    try:
        with open(exp_path, "wb") as dst:
            for l, trio in enumerate(layers):
                blob = sum(x[2] for x in trio)
                names = [os.path.basename(x[0].path) for x in trio]
                cols = [l, trio[0][1].type, trio[2][1].type, offset, blob,
                        trio[0][1].abs_off, trio[1][1].abs_off, trio[2][1].abs_off]
                line = " ".join(str(c) for c in cols)
                if any(n != shard1 for n in names):
                    line += " " + ",".join(names)
                lines.append(line)
                for e in range(n_expert):
                    for g, t, per in trio:
                        _copy_range(handles[g.path], t.abs_off + e * per, per, dst, h)
                offset += blob * n_expert
    finally:
        for fh in handles.values():
            fh.close()
    with open(os.path.join(out_dir, "native_experts.txt"), "w", newline="\n") as nf:
        nf.write("# architec native experts v%d: layer gu_type d_type offset blob_bytes gate_off up_off down_off "
                 "(n_expert %d, total %d)\n" % (version, n_expert, offset))
        nf.write("\n".join(lines) + "\n")
    if had_text is not None:
        with open(os.path.join(out_dir, "hadamard.txt"), "w", newline="\n") as hf:
            hf.write(had_text)
    return {"file": "experts.bin", "bytes": offset, "sha256": h.hexdigest(), "n_layers": n_layers,
            "n_expert": n_expert, "native_experts_version": version, "hadamard_written": had_text is not None,
            "n_embd": n_embd, "n_ff": n_ff,
            "layer_types": [[x[0][1].type, x[1][1].type, x[2][1].type] for x in layers],
            "shards": [{"name": os.path.basename(g.path), "bytes": os.path.getsize(g.path)} for g in shards]}


_QWEN_PRE = (r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}"
             r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+")


def _write_tokenizer(g, out_dir):
    tdir = os.path.join(out_dir, "tokenizer")
    os.makedirs(tdir, exist_ok=True)
    kv = g.kv
    toks = kv.get("tokenizer.ggml.tokens")
    if toks is None:
        raise ValueError("%s has no tokenizer.ggml.tokens" % g.path)
    vocab = {}
    for i, t in enumerate(toks):
        vocab.setdefault(t, i)
    with open(os.path.join(tdir, "vocab.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(vocab, f, ensure_ascii=False)
    merges = kv.get("tokenizer.ggml.merges") or []
    with open(os.path.join(tdir, "merges.txt"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(merges))
    if "tokenizer.ggml.token_type" in kv:
        with open(os.path.join(tdir, "token_type.json"), "w", newline="\n") as f:
            json.dump(kv["tokenizer.ggml.token_type"], f)
    if "tokenizer.chat_template" in kv:
        with open(os.path.join(tdir, "chat_template.jinja"), "w", encoding="utf-8", newline="\n") as f:
            f.write(kv["tokenizer.chat_template"])
    special = {k: v for k, v in kv.items() if re.match(r"^tokenizer\.ggml\.\w+_token_id$", k)}
    pre = kv.get("tokenizer.ggml.pre")
    meta = {"model": kv.get("tokenizer.ggml.model"), "pre": pre, "vocab_size": len(toks), "n_merges": len(merges),
            "special_ids": special, "add_bos_token": bool(kv.get("tokenizer.ggml.add_bos_token", False)),
            "pre_pattern": _QWEN_PRE if pre and "qwen" in str(pre).lower() else None}
    with open(os.path.join(tdir, "tokenizer.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)


# ---------------------------------------------------------------- DeepSeek-V4.1-Flash (deepseek41 / pack v-DS4)
_DS4_SKIP_CONFIG_KVS = frozenset({
    "tokenizer.ggml.tokens",
    "tokenizer.ggml.merges",
    "tokenizer.ggml.scores",
    "tokenizer.ggml.token_type",
    "tokenizer.chat_template",
    "deepseek41.engram.token_map",
})


def is_deepseek41_shards(parsed_shards):
    """True when the parsed GGUF shard list belongs to the deepseek41 (DeepSeek-V4.1-Flash) architecture."""
    return str(_kv_get(parsed_shards, "general.architecture", "") or "").lower() == "deepseek41"


def configure_low_impact_runtime():
    """Disable Windows QuickEdit freeze and lower process priority to BELOW_NORMAL for non-intrusive background I/O."""
    info = {"quickedit_disabled": False, "below_normal_priority": False}
    if os.name != "nt":
        return info
    try:
        k32 = ctypes.windll.kernel32
        h_in = k32.GetStdHandle(-10)  # STD_INPUT_HANDLE
        mode = ctypes.c_uint32(0)
        if h_in and k32.GetConsoleMode(h_in, ctypes.byref(mode)):
            new_mode = (mode.value & ~0x0040 & ~0x0020) | 0x0080  # clear QuickEdit/Insert, set ExtendedFlags
            if k32.SetConsoleMode(h_in, ctypes.c_uint32(new_mode)):
                info["quickedit_disabled"] = True
    except Exception:
        pass
    try:
        k32 = ctypes.windll.kernel32
        if k32.SetPriorityClass(k32.GetCurrentProcess(), 0x00004000):  # BELOW_NORMAL_PRIORITY_CLASS
            info["below_normal_priority"] = True
    except Exception:
        pass
    return info


class _StreamHasher:
    """Single-pass SHA-256 hasher tracking full digest, first 1 MiB digest, last 1 MiB digest, and byte count."""

    def __init__(self, edge_bytes=HEAD_TAIL_BYTES):
        self.edge_bytes = int(edge_bytes)
        self.total = 0
        self._full = hashlib.sha256()
        self._head = hashlib.sha256()
        self._head_done = 0
        self._tail_buf = bytearray()

    def update(self, data):
        if not data:
            return
        mv = memoryview(data)
        n = len(mv)
        self.total += n
        self._full.update(mv)
        if self._head_done < self.edge_bytes:
            take = min(n, self.edge_bytes - self._head_done)
            self._head.update(mv[:take])
            self._head_done += take
        if n >= self.edge_bytes:
            self._tail_buf = bytearray(mv[n - self.edge_bytes:])
        else:
            self._tail_buf.extend(mv)
            if len(self._tail_buf) > self.edge_bytes:
                del self._tail_buf[:-self.edge_bytes]

    def summary(self):
        return {
            "bytes": self.total,
            "sha256": self._full.hexdigest(),
            "head_1mib_sha256": self._head.hexdigest(),
            "tail_1mib_sha256": hashlib.sha256(self._tail_buf).hexdigest(),
        }


def hash_file_full_and_edges(path, edge_bytes=HEAD_TAIL_BYTES):
    """Independently hash a file from disk, returning bytes, sha256, head_1mib_sha256, tail_1mib_sha256."""
    sh = _StreamHasher(edge_bytes=edge_bytes)
    with open(path, "rb") as f:
        while True:
            b = f.read(CHUNK)
            if not b:
                break
            sh.update(b)
    return sh.summary()


def _volume_key(path):
    abs_p = os.path.abspath(path)
    drv, _ = os.path.splitdrive(abs_p)
    if drv:
        return drv.upper() + "\\"
    cur = abs_p
    while not os.path.exists(cur):
        parent = os.path.dirname(cur)
        if parent == cur:
            break
        cur = parent
    return os.stat(cur).st_dev


def preflight_disk_space(requirements):
    """Check free space per volume before writing any byte.

    `requirements` is a list of (target_path, add_bytes, min_remaining_bytes).
    Returns a dict mapping volume -> {free_before, add_bytes, expected_free_after, min_remaining_bytes}.
    """
    agg = {}
    for path, add_b, min_rem_b in requirements:
        if not path:
            continue
        vk = _volume_key(path)
        probe = os.path.abspath(path)
        while not os.path.exists(probe):
            parent = os.path.dirname(probe)
            if parent == probe:
                break
            probe = parent
        if vk not in agg:
            agg[vk] = {"probe": probe, "add_bytes": 0, "min_remaining_bytes": 0}
        agg[vk]["add_bytes"] += int(add_b)
        agg[vk]["min_remaining_bytes"] = max(agg[vk]["min_remaining_bytes"], int(min_rem_b))
    report = {}
    for vk, info in agg.items():
        free_b = int(shutil.disk_usage(info["probe"]).free)
        after_b = free_b - info["add_bytes"]
        if after_b < info["min_remaining_bytes"]:
            raise RuntimeError(
                "Insufficient disk space on %s: free=%.2f GiB, required=%.2f GiB, "
                "after=%.2f GiB < min_remaining=%.2f GiB"
                % (vk, free_b / (1 << 30), info["add_bytes"] / (1 << 30),
                   after_b / (1 << 30), info["min_remaining_bytes"] / (1 << 30))
            )
        report[str(vk)] = {
            "free_before_bytes": free_b,
            "add_bytes": info["add_bytes"],
            "expected_free_after_bytes": after_b,
            "min_remaining_bytes": info["min_remaining_bytes"],
        }
    return report


def _atomic_write_bytes(dst_path, data):
    os.makedirs(os.path.dirname(os.path.abspath(dst_path)), exist_ok=True)
    part = dst_path + ".part"
    with open(part, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(part, dst_path)


def _atomic_copy_verified(src_path, dst_path, *, expected_sha256=None, verify_readback=True, log_fn=None):
    """Stream-copy `src_path` -> `dst_path.part`, verify SHA-256 (+ optional readback), and atomically rename."""
    src_size = os.path.getsize(src_path)
    os.makedirs(os.path.dirname(os.path.abspath(dst_path)), exist_ok=True)
    if os.path.isfile(dst_path) and os.path.getsize(dst_path) == src_size:
        existing = hash_file_full_and_edges(dst_path)
        if expected_sha256 is None or existing["sha256"].lower() == expected_sha256.lower():
            if expected_sha256 is not None:
                if log_fn:
                    log_fn("reuse verified %s (%d B)" % (dst_path, src_size))
                return dict(existing, status="reused_verified", path=dst_path)
            src_hash = hash_file_full_and_edges(src_path)
            if existing["sha256"] == src_hash["sha256"]:
                if log_fn:
                    log_fn("reuse verified %s (%d B)" % (dst_path, src_size))
                return dict(existing, status="reused_verified", path=dst_path)

    part = dst_path + ".part"
    sh = _StreamHasher()
    t0 = time.monotonic()
    last_log = t0
    with open(src_path, "rb") as src, open(part, "wb") as dst:
        while True:
            b = src.read(CHUNK)
            if not b:
                break
            dst.write(b)
            sh.update(b)
            if log_fn and (time.monotonic() - last_log >= 20.0):
                dt = max(0.001, time.monotonic() - t0)
                log_fn("copy %s: %.1f%% (%.2f/%.2f GiB, %.0f MiB/s)" % (
                    os.path.basename(dst_path), sh.total / max(1, src_size) * 100.0,
                    sh.total / (1 << 30), src_size / (1 << 30), sh.total / (1 << 20) / dt))
                last_log = time.monotonic()
        dst.flush()
        os.fsync(dst.fileno())
    written = sh.summary()
    if written["bytes"] != src_size:
        raise IOError("size mismatch writing %s: %d != %d" % (part, written["bytes"], src_size))
    if expected_sha256 is not None and written["sha256"].lower() != expected_sha256.lower():
        raise RuntimeError("SHA-256 mismatch on %s: got %s expected %s" % (
            src_path, written["sha256"], expected_sha256))
    if verify_readback:
        rb = hash_file_full_and_edges(part)
        if rb != written:
            raise RuntimeError("readback SHA-256 mismatch on %s: written=%s readback=%s" % (part, written, rb))
    os.replace(part, dst_path)
    return dict(written, status="copied_and_verified", path=dst_path, elapsed_s=round(time.monotonic() - t0, 2))


def _ds4_plan_sizes(shards):
    """Compute exact output byte sizes for dense.bin (4K-aligned) and experts.bin (4K-aligned per expert)."""
    seen = set()
    dense_bytes = 0
    found_exp = {}
    for g in shards:
        for t in g.tensors:
            if _is_expert_or_ple(t.name):
                m = _EXPS_RE.match(t.name)
                if m and (int(m.group(1)), m.group(2)) not in found_exp:
                    found_exp[(int(m.group(1)), m.group(2))] = (g, t)
                continue
            if t.name in seen:
                continue
            seen.add(t.name)
            dense_bytes = (dense_bytes + t.nbytes + DS4_ALIGN - 1) // DS4_ALIGN * DS4_ALIGN
    if not found_exp:
        raise ValueError("deepseek41 pack: no blk.N.ffn_{gate,up,down}_exps.weight tensors found")
    n_layers = max(l for l, _ in found_exp) + 1
    n_expert = None
    exp_bytes = 0
    for l in range(n_layers):
        blob = 0
        for role in ("gate", "up", "down"):
            if (l, role) not in found_exp:
                raise ValueError("deepseek41 pack: layer %d missing ffn_%s_exps.weight" % (l, role))
            _, t = found_exp[(l, role)]
            if len(t.dims) != 3:
                raise ValueError("%s is not a 3D tensor" % t.name)
            if n_expert is None:
                n_expert = t.dims[2]
            elif t.dims[2] != n_expert:
                raise ValueError("%s: expert count %d != %d" % (t.name, t.dims[2], n_expert))
            blob += t.nbytes // n_expert
        stride = (blob + DS4_ALIGN - 1) // DS4_ALIGN * DS4_ALIGN
        exp_bytes += stride * n_expert
    return dense_bytes, exp_bytes, n_layers, n_expert


def _write_dense_ds4(shards, out_dir, *, verify_readback=True, log_fn=None):
    """Write self-contained 4096 B-aligned dense.bin (.part -> atomic) and index.txt v4 for deepseek41."""
    rows, seen = [], set()
    cur = 0
    dense_path = os.path.join(out_dir, "dense.bin")
    part_path = dense_path + ".part"
    sh = _StreamHasher()
    t0 = time.monotonic()
    with open(part_path, "wb") as dst:
        for g in shards:
            with open(g.path, "rb") as src:
                for t in g.tensors:
                    if _is_expert_or_ple(t.name) or t.name in seen:
                        continue
                    seen.add(t.name)
                    pad = cur - dst.tell()
                    if pad > 0:
                        z = b"\0" * pad
                        dst.write(z)
                        sh.update(z)
                    _copy_range(src, t.abs_off, t.nbytes, dst, sh)
                    rows.append((t.name, int(t.type), cur, int(t.nbytes), list(t.dims)))
                    cur = (cur + t.nbytes + DS4_ALIGN - 1) // DS4_ALIGN * DS4_ALIGN
        tail_pad = cur - dst.tell()
        if tail_pad > 0:
            z = b"\0" * tail_pad
            dst.write(z)
            sh.update(z)
        dst.flush()
        os.fsync(dst.fileno())
    meta = sh.summary()
    if verify_readback:
        rb = hash_file_full_and_edges(part_path)
        if rb != meta:
            raise RuntimeError("dense.bin readback SHA-256 mismatch: %s != %s" % (rb, meta))
    os.replace(part_path, dense_path)
    lines = [
        "# architec pack index v4 -- generated by tools/build_pack.py (deepseek41 self-contained) from %s"
        % os.path.basename(shards[0].path),
        "# align %d pool %d tensors %d sha256 %s" % (DS4_ALIGN, cur, len(rows), meta["sha256"]),
    ]
    for name, tid, off, nb, dims in rows:
        lines.append("%s %d %d %d %d %s" % (name, tid, off, nb, len(dims), " ".join(str(d) for d in dims)))
    _atomic_write_bytes(os.path.join(out_dir, "index.txt"), ("\n".join(lines) + "\n").encode("utf-8"))
    if log_fn:
        log_fn("dense.bin verified OK: %d tensors, %.3f GiB (%.1fs)" % (
            len(rows), cur / (1 << 30), time.monotonic() - t0))
    return rows, meta


def _write_experts_ds4(shards, out_dir, *, mirror_dir=None, verify_readback=True, log_fn=None):
    """1-pass Tee-Write 4096 B-aligned experts.bin to out_dir (+ optional mirror_dir) with atomic .part + verification."""
    found = {}
    for g in shards:
        for t in g.tensors:
            m = _EXPS_RE.match(t.name)
            if m and (int(m.group(1)), m.group(2)) not in found:
                found[(int(m.group(1)), m.group(2))] = (g, t)
    if not found:
        raise ValueError("deepseek41 pack: no blk.N.ffn_{gate,up,down}_exps.weight tensors in shards")
    n_layers = max(l for l, _ in found) + 1
    layers = []
    n_expert = None
    for l in range(n_layers):
        trio = []
        for role in ("gate", "up", "down"):
            if (l, role) not in found:
                raise ValueError("deepseek41 pack: layer %d has no ffn_%s_exps.weight" % (l, role))
            g, t = found[(l, role)]
            if len(t.dims) != 3:
                raise ValueError("%s is not a 3D tensor" % t.name)
            if n_expert is None:
                n_expert = t.dims[2]
            elif t.dims[2] != n_expert:
                raise ValueError("%s: expert count %d != %d" % (t.name, t.dims[2], n_expert))
            trio.append((g, t, t.nbytes // n_expert))
        if trio[0][1].type != trio[1][1].type:
            raise ValueError("layer %d: gate and up types differ" % l)
        layers.append(trio)
    n_embd, n_ff = layers[0][0][1].dims[0], layers[0][0][1].dims[1]
    for l, trio in enumerate(layers):
        if trio[0][1].dims[:2] != [n_embd, n_ff]:
            raise ValueError("layer %d: expert widths %s differ from layer 0 (%d, %d)"
                             % (l, trio[0][1].dims[:2], n_embd, n_ff))

    shard1 = os.path.basename(shards[0].path)
    primary_path = os.path.join(out_dir, "experts.bin")
    primary_part = primary_path + ".part"
    mirror_path = os.path.join(mirror_dir, "experts.bin") if mirror_dir else None
    mirror_part = (mirror_path + ".part") if mirror_path else None
    if mirror_dir:
        os.makedirs(mirror_dir, exist_ok=True)

    sh = _StreamHasher()
    lines = []
    offset = 0
    total_expected = sum(((sum(x[2] for x in trio) + DS4_ALIGN - 1) // DS4_ALIGN * DS4_ALIGN) * n_expert for trio in layers)
    t0 = time.monotonic()
    last_log = t0
    handles = {g.path: open(g.path, "rb") for g in shards}
    dst_m = None
    try:
        with open(primary_part, "wb") as dst_p:
            if mirror_part:
                dst_m = open(mirror_part, "wb")
            for l, trio in enumerate(layers):
                blob = sum(x[2] for x in trio)
                stride = (blob + DS4_ALIGN - 1) // DS4_ALIGN * DS4_ALIGN
                pad_b = stride - blob
                pad_zeros = b"\0" * pad_b if pad_b > 0 else b""
                names = [os.path.basename(x[0].path) for x in trio]
                cols = [l, trio[0][1].type, trio[2][1].type, offset, blob, stride,
                        trio[0][1].abs_off, trio[1][1].abs_off, trio[2][1].abs_off]
                line = " ".join(str(c) for c in cols)
                if any(n != shard1 for n in names):
                    line += " " + ",".join(names)
                lines.append(line)
                for e in range(n_expert):
                    for g, t, per in trio:
                        src = handles[g.path]
                        src.seek(t.abs_off + e * per)
                        left = per
                        while left > 0:
                            buf = src.read(min(CHUNK, left))
                            if not buf:
                                raise IOError("short read copying expert L%d E%d" % (l, e))
                            dst_p.write(buf)
                            if dst_m is not None:
                                dst_m.write(buf)
                            sh.update(buf)
                            left -= len(buf)
                    if pad_b > 0:
                        dst_p.write(pad_zeros)
                        if dst_m is not None:
                            dst_m.write(pad_zeros)
                        sh.update(pad_zeros)
                offset += stride * n_expert
                if log_fn and (time.monotonic() - last_log >= 20.0 or l == n_layers - 1):
                    dt = max(0.001, time.monotonic() - t0)
                    log_fn("experts.bin tee L%02d/%02d: %.1f%% (%.2f/%.2f GiB, %.0f MiB/s)" % (
                        l + 1, n_layers, offset / max(1, total_expected) * 100.0,
                        offset / (1 << 30), total_expected / (1 << 30), offset / (1 << 20) / dt))
                    last_log = time.monotonic()
            dst_p.flush()
            os.fsync(dst_p.fileno())
            if dst_m is not None:
                dst_m.flush()
                os.fsync(dst_m.fileno())
    finally:
        if dst_m is not None:
            dst_m.close()
        for fh in handles.values():
            fh.close()

    written = sh.summary()
    if written["bytes"] != offset:
        raise RuntimeError("experts.bin byte count mismatch: %d != %d" % (written["bytes"], offset))

    mirror_verified = False
    if verify_readback:
        if log_fn:
            log_fn("verifying experts.bin readback SHA-256 (%s)..." % (
                "primary + mirror parallel" if mirror_part else "primary"))
        t_v = time.monotonic()
        if mirror_part:
            with ThreadPoolExecutor(max_workers=2) as pool:
                fp = pool.submit(hash_file_full_and_edges, primary_part)
                fm = pool.submit(hash_file_full_and_edges, mirror_part)
                rb_p, rb_m = fp.result(), fm.result()
            if rb_p != written:
                raise RuntimeError("primary experts.bin readback mismatch: %s != %s" % (rb_p, written))
            if rb_m != written:
                raise RuntimeError("mirror experts.bin readback mismatch: %s != %s" % (rb_m, written))
            mirror_verified = True
        else:
            rb_p = hash_file_full_and_edges(primary_part)
            if rb_p != written:
                raise RuntimeError("primary experts.bin readback mismatch: %s != %s" % (rb_p, written))
        if log_fn:
            log_fn("experts.bin readback verified OK in %.1fs (sha256=%s...)" % (
                time.monotonic() - t_v, written["sha256"][:16]))

    os.replace(primary_part, primary_path)
    if mirror_part and mirror_path:
        os.replace(mirror_part, mirror_path)

    nf_text = (
        "# architec native experts v6: layer gu_type d_type offset blob_bytes stride_bytes "
        "gate_off up_off down_off (n_expert %d, total %d, align %d)\n" % (n_expert, offset, DS4_ALIGN)
        + "\n".join(lines) + "\n"
    )
    _atomic_write_bytes(os.path.join(out_dir, "native_experts.txt"), nf_text.encode("utf-8"))
    return {
        "file": "experts.bin",
        "bytes": offset,
        "align_bytes": DS4_ALIGN,
        "sha256": written["sha256"],
        "head_1mib_sha256": written["head_1mib_sha256"],
        "tail_1mib_sha256": written["tail_1mib_sha256"],
        "mirror_path": mirror_path,
        "mirror_verified": mirror_verified,
        "n_layers": n_layers,
        "n_expert": n_expert,
        "native_experts_version": 6,
        "hadamard_written": False,
        "n_embd": n_embd,
        "n_ff": n_ff,
        "layer_types": [[x[0][1].type, x[1][1].type, x[2][1].type] for x in layers],
        "shards": [{"name": os.path.basename(g.path), "bytes": os.path.getsize(g.path)} for g in shards],
        "elapsed_s": round(time.monotonic() - t0, 2),
    }


def _write_ds4_metadata(shard0, out_dir):
    """Export complete deepseek41 model_config.json (preserving all small arrays) and engram_token_map.bin."""
    cfg = {}
    for k, v in shard0.kv.items():
        if k in _DS4_SKIP_CONFIG_KVS:
            continue
        cfg[k] = v
    _atomic_write_bytes(
        os.path.join(out_dir, "model_config.json"),
        (json.dumps(cfg, ensure_ascii=False, indent=2) + "\n").encode("utf-8"),
    )
    tmap_info = None
    tmap = shard0.kv.get("deepseek41.engram.token_map")
    if isinstance(tmap, list) and tmap:
        raw = struct.pack("<%di" % len(tmap), *[int(x) for x in tmap])
        tmap_path = os.path.join(out_dir, "engram_token_map.bin")
        _atomic_write_bytes(tmap_path, raw)
        tmap_info = {"file": "engram_token_map.bin", "count": len(tmap), "bytes": len(raw),
                     "sha256": hashlib.sha256(raw).hexdigest()}
    return {"kv_count": len(cfg), "engram_token_map": tmap_info}


def build_pack_ds4(
    shard_paths,
    out_dir,
    *,
    mirror_dir=None,
    engram_src=None,
    engram_dst=None,
    dspark_src=None,
    mmproj_src=None,
    mmproj_dst=None,
    min_free_out_gib=300.0,
    min_free_mirror_gib=130.0,
    expected_sha256=None,
    low_impact=False,
    verify_readback=True,
    log_fn=None,
):
    """Build a self-contained pack v-DS4 for deepseek41 (4096 B-aligned dense/experts, 1-pass Tee Write, .part atomic)."""
    rt_info = configure_low_impact_runtime() if low_impact else None
    parsed = [Gguf(p) for p in shard_paths]
    if not is_deepseek41_shards(parsed):
        raise ValueError("build_pack_ds4 called on non-deepseek41 shards")

    dense_est, exp_est, n_layers, n_expert = _ds4_plan_sizes(parsed)
    exp_sha = expected_sha256 or {}
    shard0_size = os.path.getsize(shard_paths[0])
    dspark_dst = os.path.join(out_dir, "dspark", os.path.basename(dspark_src)) if dspark_src else None
    if mmproj_src and not mmproj_dst:
        mmproj_dst = os.path.join(os.path.dirname(os.path.abspath(out_dir)), "mmproj", os.path.basename(mmproj_src))
    if engram_src and not engram_dst:
        if not mirror_dir:
            raise ValueError("engram_src requires engram_dst or mirror_dir")
        engram_dst = os.path.join(mirror_dir, "engram_q5_k.gguf")

    reqs = [(out_dir, dense_est + exp_est + shard0_size + (32 << 20), int(min_free_out_gib * (1 << 30)))]
    if dspark_src:
        reqs.append((dspark_dst, os.path.getsize(dspark_src), int(min_free_out_gib * (1 << 30))))
    if mmproj_src:
        reqs.append((mmproj_dst, os.path.getsize(mmproj_src), int(min_free_out_gib * (1 << 30))))
    if mirror_dir:
        reqs.append((mirror_dir, exp_est, int(min_free_mirror_gib * (1 << 30))))
    if engram_src:
        reqs.append((engram_dst, os.path.getsize(engram_src), int(min_free_mirror_gib * (1 << 30))))
    preflight = preflight_disk_space(reqs)

    os.makedirs(out_dir, exist_ok=True)
    t_all = time.monotonic()

    # 1. Header shard1 verbatim copy + model_config.json + engram_token_map.bin + tokenizer/ + initial STRP
    hdr_dst = os.path.join(out_dir, "header_shard1.gguf")
    hdr_res = _atomic_copy_verified(
        shard_paths[0], hdr_dst,
        expected_sha256=exp_sha.get(os.path.basename(shard_paths[0])),
        verify_readback=verify_readback, log_fn=log_fn,
    )
    meta_res = _write_ds4_metadata(parsed[0], out_dir)
    _write_tokenizer(parsed[0], out_dir)
    strp_path = os.path.join(out_dir, "expert-profile-init.bin")
    strp_n = write_initial_expert_profile(strp_path, n_layers=n_layers, n_expert=n_expert)

    # 2. Self-contained 4096 B-aligned dense.bin
    dense_rows, dense_meta = _write_dense_ds4(parsed, out_dir, verify_readback=verify_readback, log_fn=log_fn)

    # 3. 1-pass Tee-Write 4096 B-aligned experts.bin (+ optional mirror_dir/experts.bin)
    exp_src = _write_experts_ds4(parsed, out_dir, mirror_dir=mirror_dir, verify_readback=verify_readback, log_fn=log_fn)

    # 4. Companion artifacts (dspark, mmproj, engram_q5_k) via atomic .part + SHA-256 verification
    companions = {}
    if dspark_src:
        companions["dspark"] = _atomic_copy_verified(
            dspark_src, dspark_dst,
            expected_sha256=exp_sha.get(os.path.basename(dspark_src)),
            verify_readback=verify_readback, log_fn=log_fn,
        )
    if mmproj_src:
        companions["mmproj"] = _atomic_copy_verified(
            mmproj_src, mmproj_dst,
            expected_sha256=exp_sha.get(os.path.basename(mmproj_src)),
            verify_readback=verify_readback, log_fn=log_fn,
        )
    if engram_src:
        companions["engram_q5_k"] = _atomic_copy_verified(
            engram_src, engram_dst,
            expected_sha256=exp_sha.get(os.path.basename(engram_src)),
            verify_readback=verify_readback, log_fn=log_fn,
        )

    exp_src["pack_format"] = "v-DS4"
    exp_src["architecture"] = "deepseek41"
    exp_src["dense"] = dense_meta
    exp_src["header_shard1"] = hdr_res
    exp_src["metadata"] = meta_res
    exp_src["initial_profile"] = {"file": "expert-profile-init.bin", "pairs": strp_n}
    exp_src["companions"] = companions
    exp_src["preflight"] = preflight
    if rt_info is not None:
        exp_src["runtime"] = rt_info
    _atomic_write_bytes(
        os.path.join(out_dir, "experts.bin.src.json"),
        (json.dumps(exp_src, ensure_ascii=False, indent=2) + "\n").encode("utf-8"),
    )
    return {
        "pack_format": "v-DS4",
        "architecture": "deepseek41",
        "dense_bytes": dense_meta["bytes"],
        "dense_sha256": dense_meta["sha256"],
        "tensors": len(dense_rows),
        "experts_bytes": exp_src["bytes"],
        "experts_sha256": exp_src["sha256"],
        "experts_head_1mib_sha256": exp_src["head_1mib_sha256"],
        "experts_tail_1mib_sha256": exp_src["tail_1mib_sha256"],
        "mirror_verified": exp_src["mirror_verified"],
        "n_layers": n_layers,
        "n_expert": n_expert,
        "n_shards": len(parsed),
        "native_experts_version": 6,
        "align_bytes": DS4_ALIGN,
        "hadamard_written": False,
        "header_shard1_sha256": hdr_res["sha256"],
        "companions": companions,
        "elapsed_s": round(time.monotonic() - t_all, 2),
    }


def build_pack(shard1, shard2=None, out_dir=None, *, shards=None, **kwargs):
    """Write dense.bin/index.txt/experts.bin/native_experts.txt/tokenizer/ into out_dir. Returns a summary dict.

    Accepts either the legacy 2-shard call `build_pack(shard1, shard2, out_dir)` or an N-shard list via
    `build_pack([s1, s2, ...], out_dir=out_dir)` / `build_pack(None, out_dir=out_dir, shards=[s1, ...])`.
    Automatically dispatches to `build_pack_ds4` when `general.architecture == "deepseek41"`.
    """
    if shards is not None:
        shard_paths = [p for p in shards if p]
    elif isinstance(shard1, (list, tuple)):
        shard_paths = [p for p in shard1 if p]
        if out_dir is None and shard2 is not None:
            out_dir = shard2
    else:
        shard_paths = [p for p in (shard1, shard2) if p]
    if not shard_paths:
        raise ValueError("at least one GGUF shard is required")
    if not out_dir:
        raise ValueError("out_dir is required")
    parsed_probe = [Gguf(shard_paths[0])]
    if is_deepseek41_shards(parsed_probe):
        ds4_keys = {
            "mirror_dir", "engram_src", "engram_dst", "dspark_src", "mmproj_src", "mmproj_dst",
            "min_free_out_gib", "min_free_mirror_gib", "expected_sha256", "low_impact",
            "verify_readback", "log_fn",
        }
        ds4_kw = {k: v for k, v in kwargs.items() if k in ds4_keys}
        return build_pack_ds4(shard_paths, out_dir, **ds4_kw)
    os.makedirs(out_dir, exist_ok=True)
    parsed = parsed_probe + [Gguf(p) for p in shard_paths[1:]]
    rows, conv, pool = _write_dense(parsed, out_dir)
    src = _write_experts(parsed, out_dir)
    _write_tokenizer(parsed[0], out_dir)
    with open(os.path.join(out_dir, "conversions.json"), "w", newline="\n") as f:
        json.dump({"tool": "tools/build_pack.py", "dense_pool_bytes": pool, "tensors": conv}, f, indent=1)
    with open(os.path.join(out_dir, "experts.bin.src.json"), "w", newline="\n") as f:
        json.dump(src, f, indent=1)
    return {"dense_bytes": pool, "tensors": len(rows), "experts_bytes": src["bytes"],
            "n_layers": src["n_layers"], "n_expert": src["n_expert"], "n_shards": len(parsed),
            "native_experts_version": src["native_experts_version"], "hadamard_written": src["hadamard_written"]}


# ---------------------------------------------------------------- expert profile
def _write_strp_v1(path, n_layers, n_expert, ordered_pairs):
    """Write an STRP v1 expert profile given an exhaustive rank-ordered list of (layer, expert) pairs."""
    n = n_layers * n_expert
    if len(ordered_pairs) != n:
        raise ValueError("ordered_pairs length %d != %d" % (len(ordered_pairs), n))
    pairs = bytearray()
    ranks = [-1] * n
    for r, (l, e) in enumerate(ordered_pairs):
        if not (0 <= l < n_layers and 0 <= e < n_expert):
            raise ValueError("pair (%d, %d) out of range for %dx%d" % (l, e, n_layers, n_expert))
        idx = l * n_expert + e
        if ranks[idx] != -1:
            raise ValueError("duplicate pair (%d, %d) in ordered_pairs" % (l, e))
        pairs += struct.pack("<2H", l, e)
        ranks[idx] = r
    tmp_path = str(path) + ".tmp"
    with open(tmp_path, "wb") as f:
        f.write(b"STRP")
        f.write(struct.pack("<5I", 1, n_layers, n_expert, n, n))
        f.write(bytes(pairs))
        f.write(struct.pack("<%di" % n, *ranks))
    os.replace(tmp_path, path)
    return n


def write_initial_expert_profile(path, n_layers=48, n_expert=512):
    """STRP v1 profile ranking every (layer, expert), layers round-robin so every layer gets top slots evenly."""
    ordered = [(l, e) for e in range(n_expert) for l in range(n_layers)]
    return _write_strp_v1(path, n_layers, n_expert, ordered)


def parse_routing_traces(trace_paths, n_layers=40, n_expert=256):
    """Aggregate `--dump-routing` binary trace files (<2i layer,k | <ki ids | <kf weights) into counts & weight sums."""
    if n_layers <= 0 or n_expert <= 0:
        raise ValueError("n_layers and n_expert must be positive")
    n = n_layers * n_expert
    counts = [0] * n
    weight_sums = [0.0] * n
    records = 0
    lookups = 0
    for tp in trace_paths:
        with open(tp, "rb") as f:
            raw = f.read()
        off = 0
        limit = len(raw)
        while off + 8 <= limit:
            layer, k = struct.unpack_from("<2i", raw, off)
            if k <= 0 or k > 64 or not (0 <= layer < n_layers):
                raise ValueError("invalid routing record at byte %d in %s (layer=%d, k=%d)" % (off, tp, layer, k))
            step_bytes = 8 + k * 8
            if off + step_bytes > limit:
                raise ValueError("truncated routing record at byte %d in %s" % (off, tp))
            ids = struct.unpack_from("<%di" % k, raw, off + 8)
            ws = struct.unpack_from("<%df" % k, raw, off + 8 + k * 4)
            off += step_bytes
            records += 1
            base = layer * n_expert
            for j in range(k):
                eid = ids[j]
                if not (0 <= eid < n_expert):
                    raise ValueError("expert id %d out of range [0, %d) in %s" % (eid, n_expert, tp))
                idx = base + eid
                counts[idx] += 1
                wv = ws[j]
                if math.isfinite(wv) and wv > 0.0:
                    weight_sums[idx] += wv
                lookups += 1
    if lookups == 0:
        raise ValueError("no routing lookups found in trace_paths")
    return {"counts": counts, "weight_sums": weight_sums, "records": records, "lookups": lookups}


def write_calibrated_expert_profile(path, trace_paths, n_layers=40, n_expert=256, min_per_layer=176):
    """Build a layer-asymmetric STRP v1 profile from `--dump-routing` traces with a per-layer minimum floor.

    1. Ranks 0 .. n_layers*floor_k - 1 interleave each layer's top `floor_k` experts round-robin so small L1 budgets
       never starve any layer.
    2. Remaining observed experts (`count > 0`) are ranked globally across all layers by descending empirical routing
       frequency `(-count, -weight_sum, within_layer_rank, layer, expert)` so high-entropy layers receive extra L1 slots
       where marginal hit rate gain is largest.
    3. Unobserved tail experts (`count == 0`) fall back to round-robin `(within_layer_rank, layer, expert)`.
    """
    agg = parse_routing_traces(trace_paths, n_layers=n_layers, n_expert=n_expert)
    counts = agg["counts"]
    weight_sums = agg["weight_sums"]
    floor_k = max(0, min(int(min_per_layer), n_expert))

    layer_sorted = []
    for l in range(n_layers):
        base = l * n_expert
        exps = list(range(n_expert))
        exps.sort(key=lambda e: (-counts[base + e], -weight_sums[base + e], e))
        layer_sorted.append(exps)

    ordered = []
    for j in range(floor_k):
        for l in range(n_layers):
            ordered.append((l, layer_sorted[l][j]))

    observed_rest = []
    unobserved_rest = []
    for l in range(n_layers):
        base = l * n_expert
        for j in range(floor_k, n_expert):
            e = layer_sorted[l][j]
            c = counts[base + e]
            if c > 0:
                observed_rest.append((-c, -weight_sums[base + e], j, l, e))
            else:
                unobserved_rest.append((j, l, e))
    observed_rest.sort()
    unobserved_rest.sort()
    for _, _, _, l, e in observed_rest:
        ordered.append((l, e))
    for _, l, e in unobserved_rest:
        ordered.append((l, e))

    n = _write_strp_v1(path, n_layers, n_expert, ordered)
    observed_total = sum(1 for c in counts if c > 0)
    return {
        "ranked": n,
        "n_layers": n_layers,
        "n_expert": n_expert,
        "min_per_layer": floor_k,
        "records": agg["records"],
        "lookups": agg["lookups"],
        "observed_experts": observed_total,
    }


# ---------------------------------------------------------------- mmproj BF16 -> Q8_0
def _q8_0_quantize(raw, n_elems, src_type):
    """Bytes of Q8_0 blocks (fp16 d, 32 x int8) for a F32/F16/BF16 buffer."""
    if _np is not None:
        x = _to_f32_np(raw, src_type).reshape(-1, 32)
        amax = _np.abs(x).max(axis=1)
        d16 = (amax / 127.0).astype(_np.float16)
        d32 = d16.astype(_np.float32)
        safe = _np.where(d32 == 0, 1.0, d32)[:, None]
        q = _np.clip(_np.rint(x / safe), -127, 127).astype(_np.int8)
        q[d32 == 0] = 0
        out = _np.empty((x.shape[0], 34), dtype=_np.uint8)
        out[:, :2] = d16.view(_np.uint8).reshape(-1, 2)
        out[:, 2:] = q.view(_np.uint8)
        return out.tobytes()
    vals = _to_f32_list(raw, n_elems, src_type)
    out = bytearray()
    for i in range(0, n_elems, 32):
        blk = vals[i:i + 32]
        d = max(abs(v) for v in blk) / 127.0
        d16 = struct.pack("<e", d)
        d = struct.unpack("<e", d16)[0]
        out += d16
        if d == 0:
            out += bytes(32)
        else:
            out += struct.pack("<32b", *[max(-127, min(127, round(v / d))) for v in blk])
    return bytes(out)


def _to_f32_np(raw, src_type):
    if src_type == T_F32:
        return _np.frombuffer(raw, dtype="<f4").astype(_np.float32)
    if src_type == T_F16:
        return _np.frombuffer(raw, dtype="<f2").astype(_np.float32)
    return (_np.frombuffer(raw, dtype="<u2").astype(_np.uint32) << 16).view(_np.float32)


def _to_f32_list(raw, n, src_type):
    if src_type == T_F32:
        return list(struct.unpack("<%df" % n, raw))
    if src_type == T_F16:
        return list(struct.unpack("<%de" % n, raw))
    u = struct.unpack("<%dH" % n, raw)
    return list(struct.unpack("<%df" % n, struct.pack("<%dI" % n, *[v << 16 for v in u])))


def _bf16_to_f32_bytes(raw, n):
    if _np is not None:
        return (_np.frombuffer(raw, dtype="<u2").astype(_np.uint32) << 16).astype("<u4").tobytes()
    u = struct.unpack("<%dH" % n, raw)
    return struct.pack("<%dI" % n, *[v << 16 for v in u])


def _mmproj_plan(t, *, is_ds41v=False):
    """Target type of one mmproj tensor."""
    lname = t.name
    if (len(t.dims) == 2 and t.dims[0] % 32 == 0 and t.type in (T_F32, T_F16, T_BF16)
            and not any(s in lname for s in ("patch_embd", "position_embd", "pos_embd", "token_embd", "image_newline"))):
        # DeepSeek-ViT (32-layer SwiGLU + 3x3 aligner MLP): keep high-dynamic-range SwiGLU ffn_down and
        # final projector mm.1/mm.2 in F16 so activations stay FP32 (achieves >= 0.9998 cosine vs BF16).
        if is_ds41v and (lname.endswith(".ffn_down.weight") or lname in ("mm.1.weight", "mm.2.weight")):
            return T_F16
        return T_Q8_0
    if t.type == T_BF16:
        return T_F32
    return t.type


def convert_mmproj_to_q8_0(src_gguf, dst_gguf):
    """Rewrite a mmproj GGUF: KVs kept verbatim, 2D linear weights -> Q8_0 (or F16 for ds41v sensitive layers),
    other BF16 -> F32. Returns a stats dict."""
    g = Gguf(src_gguf)
    al = g.alignment
    is_ds41v = str(g.kv.get("clip.projector_type") or "").lower() == "deepseek41v"
    plan = [(t, _mmproj_plan(t, is_ds41v=is_ds41v)) for t in g.tensors]
    infos = bytearray()
    off = 0
    new_sizes = []
    for t, nt in plan:
        be, bb = block_geometry(nt)
        size = t.n_elems // be * bb
        new_sizes.append(size)
        nb = t.name.encode("utf-8")
        infos += struct.pack("<Q", len(nb)) + nb + struct.pack("<I", len(t.dims))
        infos += struct.pack("<%dQ" % len(t.dims), *t.dims) + struct.pack("<IQ", nt, off)
        off = (off + size + al - 1) // al * al
    stats = {"q8_0": 0, "f32": 0, "kept": 0}
    with open(src_gguf, "rb") as src, open(dst_gguf, "wb") as dst:
        dst.write(GGUF_MAGIC + struct.pack("<IQQ", 3, g.n_tensors, g.n_kv))
        src.seek(g.kv_start)
        dst.write(src.read(g.kv_end - g.kv_start))
        dst.write(infos)
        _pad(dst, (-dst.tell()) % al)
        data0 = dst.tell()
        pos = 0
        for (t, nt), size in zip(plan, new_sizes):
            _pad(dst, pos - (dst.tell() - data0))
            src.seek(t.abs_off)
            raw = src.read(t.nbytes)
            if len(raw) != t.nbytes:
                raise IOError("short read on %s" % t.name)
            if nt == t.type:
                dst.write(raw)
                stats["kept"] += 1
            elif nt == T_Q8_0:
                dst.write(_q8_0_quantize(raw, t.n_elems, t.type))
                stats["q8_0"] += 1
            elif nt == T_F16:
                f32_raw = _bf16_to_f32_bytes(raw, t.n_elems) if t.type == T_BF16 else raw
                dst.write(_f32_to_f16_bytes(f32_raw, t.n_elems))
                stats["f16"] = stats.get("f16", 0) + 1
            else:  # BF16 -> F32
                dst.write(_bf16_to_f32_bytes(raw, t.n_elems))
                stats["f32"] += 1
            pos = (pos + size + al - 1) // al * al
        _pad(dst, pos - (dst.tell() - data0))
    return stats


# ---------------------------------------------------------------- CLI
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pack")
    p.add_argument("paths", nargs="+", metavar="SHARD ... OUT_DIR",
                   help="One or more input GGUF shards followed by the output pack directory")
    p.add_argument("--mirror-dir", default=None, help="Optional mirror directory for 1-pass Tee-Write experts.bin (deepseek41)")
    p.add_argument("--engram-src", default=None, help="Optional Engram Q5_K shard path to copy & verify (deepseek41)")
    p.add_argument("--engram-dst", default=None, help="Optional Engram Q5_K destination path")
    p.add_argument("--dspark-src", default=None, help="Optional DSpark GGUF path to copy & verify into OUT_DIR/dspark/")
    p.add_argument("--mmproj-src", default=None, help="Optional mmproj GGUF path to copy & verify")
    p.add_argument("--mmproj-dst", default=None, help="Optional mmproj destination path")
    p.add_argument("--manifest-json", default=None, help="Optional download_manifest_verified.json for source SHA-256 checks")
    p.add_argument("--min-free-out-gib", type=float, default=300.0, help="Preflight min free GiB on output drive (deepseek41)")
    p.add_argument("--min-free-mirror-gib", type=float, default=130.0, help="Preflight min free GiB on mirror drive (deepseek41)")
    p.add_argument("--low-impact", action="store_true", help="Set BELOW_NORMAL priority and disable QuickEdit on Windows")
    p.add_argument("--no-readback-verify", action="store_true", help="Skip independent post-write readback SHA-256 check")
    p.add_argument("--verbose", action="store_true", help="Print progress logs to stderr")
    p = sub.add_parser("profile")
    p.add_argument("path")
    p.add_argument("--layers", type=int, default=48)
    p.add_argument("--experts", type=int, default=512)
    p.add_argument("--from-routing", nargs="+", default=None, metavar="TRACE",
                   help="One or more --dump-routing binary trace files for layer-asymmetric frequency calibration")
    p.add_argument("--min-per-layer", type=int, default=176,
                   help="Minimum top experts per layer placed in the round-robin prefix before global frequency ranking")
    p = sub.add_parser("mmproj")
    p.add_argument("src")
    p.add_argument("dst")
    a = ap.parse_args(argv)
    if a.cmd == "pack":
        if len(a.paths) < 2:
            ap.error("pack requires at least one GGUF shard and an output directory")
        exp_sha = {}
        if a.manifest_json:
            with open(a.manifest_json, "r", encoding="utf-8") as mf:
                mdata = json.load(mf)
            for item in mdata.get("files", []):
                if item.get("path") and item.get("sha256"):
                    exp_sha[os.path.basename(item["path"])] = str(item["sha256"]).lower()
        log_fn = (lambda msg: print("[%s] %s" % (time.strftime("%H:%M:%S"), msg), file=sys.stderr, flush=True)) if a.verbose else None
        print(json.dumps(build_pack(
            a.paths[:-1], out_dir=a.paths[-1],
            mirror_dir=a.mirror_dir, engram_src=a.engram_src, engram_dst=a.engram_dst,
            dspark_src=a.dspark_src, mmproj_src=a.mmproj_src, mmproj_dst=a.mmproj_dst,
            min_free_out_gib=a.min_free_out_gib, min_free_mirror_gib=a.min_free_mirror_gib,
            expected_sha256=exp_sha or None, low_impact=a.low_impact,
            verify_readback=not a.no_readback_verify, log_fn=log_fn,
        ), ensure_ascii=False))
    elif a.cmd == "profile":
        if a.from_routing:
            print(json.dumps(write_calibrated_expert_profile(
                a.path, a.from_routing, n_layers=a.layers, n_expert=a.experts, min_per_layer=a.min_per_layer
            )))
        else:
            print("ranked", write_initial_expert_profile(a.path, a.layers, a.experts))
    else:
        print(json.dumps(convert_mmproj_to_q8_0(a.src, a.dst)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
