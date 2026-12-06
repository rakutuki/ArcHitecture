# Origin: own (ArcHitecture)
"""Unit tests for own.weights.b70_pack_converter (.b70w v1 offline weight layout converter)."""
import os
import random
import struct
import tempfile
import unittest
from pathlib import Path

from own.weights import b70_pack_converter as bc


def _f32_to_f16_bytes(val: float) -> bytes:
    return struct.pack("<e", val)


def _make_iq4nl_row(rng: random.Random, cols: int) -> bytes:
    assert cols % 32 == 0
    out = bytearray()
    for _ in range(cols // 32):
        d = rng.choice((0.0625, 0.125, -0.25, 0.5))
        out += _f32_to_f16_bytes(d)
        out += bytes(rng.randrange(0, 256) for _ in range(16))
    return bytes(out)


def _make_q2_0_row(rng: random.Random, cols: int) -> bytes:
    assert cols % 64 == 0
    out = bytearray()
    for _ in range(cols // 64):
        d = rng.choice((0.03125, 0.125, -0.5, 0.25))
        out += _f32_to_f16_bytes(d)
        out += bytes(rng.randrange(0, 256) for _ in range(16))
    return bytes(out)


class TestB70PackConverter(unittest.TestCase):
    def test_synthetic_iq4nl_and_q2_0_roundtrip_exact(self):
        rng = random.Random(42)
        rows, cols = 32, 64  # small multiples of ROW_TILE=16 and K_BLOCK=32, 64 for Q2_0
        for gtype, mk in ((bc.TYPE_IQ4_NL, _make_iq4nl_row), (bc.TYPE_Q2_0, _make_q2_0_row)):
            raw = b"".join(mk(rng, cols) for _ in range(rows))
            sc_p, qs_p = bc.decode_down_matrix_planar(raw, gtype, rows, cols)
            sc_t, qs_t = bc.tile_for_b70_sg16(sc_p, qs_p, rows, cols)
            err = bc.verify_tiled_against_raw(raw, sc_t, qs_t, gtype, rows, cols)
            self.assertEqual(err, 0.0, f"expected lossless transform for ggml type {gtype}")
            # Verify every single element across the whole synthetic matrix
            for r in range(rows):
                for c in range(cols):
                    self.assertEqual(
                        bc.reference_down_value(raw, gtype, cols, r, c),
                        bc.tiled_down_value(sc_t, qs_t, cols, r, c),
                    )

    def test_convert_pack_builds_valid_b70w_file(self):
        rng = random.Random(123)
        n_embd, n_ff, n_expert = 32, 64, 2
        # Build synthetic native_experts.txt + experts.bin with 2 layers (L0=IQ4_NL, L1=Q2_0)
        d0_row = (n_ff // 32) * 18
        d1_row = (n_ff // 64) * 18
        gu_dummy = 64  # per gate / up
        b0 = 2 * gu_dummy + n_embd * d0_row
        b1 = 2 * gu_dummy + n_embd * d1_row

        with tempfile.TemporaryDirectory(prefix="b70w-test-") as td:
            pack = Path(td) / "pack"
            pack.mkdir()
            (pack / "native_experts.txt").write_text(
                f"# test xs1 (n_expert {n_expert}, total {b0 * n_expert + b1 * n_expert})\n"
                f"0 21 {bc.TYPE_IQ4_NL} 0 {b0} 0 0 0\n"
                f"1 22 {bc.TYPE_Q2_0} {b0 * n_expert} {b1} 0 0 0\n",
                encoding="utf-8",
            )
            blobs = bytearray()
            for l, mk in ((0, _make_iq4nl_row), (1, _make_q2_0_row)):
                for _e in range(n_expert):
                    blobs += b"\xAA" * (2 * gu_dummy)
                    blobs += b"".join(mk(rng, n_ff) for _ in range(n_embd))
            (pack / "experts.bin").write_bytes(bytes(blobs))

            # Patch n_embd / n_ff for synthetic small test
            orig_parse = bc.parse_native_experts
            try:
                bc.parse_native_experts = lambda p: orig_parse(p, n_embd=n_embd, n_ff=n_ff)
                out_file = Path(td) / "test.b70w"
                res = bc.convert_pack(pack, out_file, layers=[0, 1], max_experts=2, alignment=4096, verify=True)
            finally:
                bc.parse_native_experts = orig_parse

            self.assertEqual(res["entry_count"], 4)
            self.assertEqual(res["max_verify_err"], 0.0)
            data = out_file.read_bytes()
            magic, ver, flags, nl, ne, he, ff, cnt, aln, tbl_off, pay_off, tot, _h = struct.unpack(
                bc.HEADER_FMT, data[: struct.calcsize(bc.HEADER_FMT)]
            )
            self.assertEqual((magic, ver, flags, nl, ne, he, ff, cnt, aln, tot),
                             (b"B70W", 1, 1, 2, n_expert, n_embd, n_ff, 4, 4096, len(data)))
            self.assertEqual(tbl_off, bc.B70W_HEADER_BYTES)
            self.assertEqual(pay_off % 4096, 0)
            # Check all 4 table entries have non-overlapping bounds inside payload
            for i in range(cnt):
                off = tbl_off + i * struct.calcsize(bc.ENTRY_FMT)
                layer, exp, role, gtype, r, c, doff, sb, qoff, qb = struct.unpack(
                    bc.ENTRY_FMT, data[off : off + struct.calcsize(bc.ENTRY_FMT)]
                )
                self.assertEqual((role, r, c, doff % 64, qoff % 64, qb), (bc.ROLE_DOWN, n_embd, n_ff, 0, 0, n_embd * n_ff))
                self.assertEqual(gtype, bc.TYPE_IQ4_NL if layer == 0 else bc.TYPE_Q2_0)
                self.assertLessEqual(doff + qoff + qb, len(data))

    def test_missing_layer_raises(self):
        with tempfile.TemporaryDirectory(prefix="b70w-err-") as td:
            pack = Path(td) / "pack"
            pack.mkdir()
            (pack / "native_experts.txt").write_text("# xs1 (n_expert 1, total 1)\n0 21 20 0 1152000 0 0 0\n", encoding="utf-8")
            (pack / "experts.bin").write_bytes(b"\x00")
            with self.assertRaises(ValueError):
                bc.convert_pack(pack, Path(td) / "x.b70w", layers=[99])


if __name__ == "__main__":
    unittest.main()
