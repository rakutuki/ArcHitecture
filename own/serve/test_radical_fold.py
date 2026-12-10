# Origin: own (ArcHitecture)
# SPDX-License-Identifier: MIT
"""Unit tests for Layer 0 radical folding (own/serve/radical_fold.py)."""
import copy
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from own.serve import radical_fold as rf


class TestRadicalTable(unittest.TestCase):
    def test_count_and_ranges(self):
        self.assertEqual(rf.RADICAL_COUNT, 328)
        keys = sorted(rf._RADICAL_TABLE)
        self.assertEqual(len(keys), 328)
        kangxi = [k for k in keys if 0x2F00 <= k <= 0x2FD5]
        supp = [k for k in keys if 0x2E80 <= k <= 0x2EFF]
        self.assertEqual((len(kangxi), len(supp)), (214, 114))
        self.assertEqual(len(kangxi) + len(supp), len(keys))
        self.assertFalse([k for k in keys if 0x31C0 <= k <= 0x31EF])  # CJK strokes are not folded

    def test_targets_are_unified_ideographs(self):
        for src, dst in rf._RADICAL_TABLE.items():
            self.assertTrue(0x3400 <= dst <= 0x9FFF or 0xF900 <= dst <= 0xFAFF or 0x20000 <= dst <= 0x2FA1F,
                            "U+%04X -> U+%04X" % (src, dst))

    def test_examples(self):
        self.assertEqual(rf.fold_radicals("⼿"), "手")
        self.assertEqual(rf.fold_radicals("⼀"), "一")
        self.assertEqual(rf.fold_radicals("⺄"), "乙")
        self.assertEqual(rf.fold_radicals("⻤"), "鬼")
        self.assertEqual(rf.fold_radicals("⼿⼀⺄⻤"), "手一乙鬼")

    def test_no_nfkc(self):
        s = "Ａ１①㈱℃㎞ abc 日本語"
        out = rf.fold_radicals(s)
        self.assertEqual(out, s)
        self.assertIs(out, s)  # unchanged text keeps object identity (C-level fast path)


class TestKillSwitch(unittest.TestCase):
    def test_default_enabled(self):
        self.assertTrue(rf.is_radical_fold_enabled({}))

    def test_disable_tokens(self):
        for key in ("ARCHI_FOLD_RADICALS", "ARCH_FOLD_RADICALS"):
            for v in ("0", "false", "OFF", " no "):
                self.assertFalse(rf.is_radical_fold_enabled({key: v}), (key, v))
            self.assertTrue(rf.is_radical_fold_enabled({key: "1"}))
        self.assertTrue(rf.is_radical_fold_enabled({"ARCHI_FOLD_RADICALS": "1", "ARCH_FOLD_RADICALS": "0"}))
        self.assertFalse(rf.is_radical_fold_enabled({"ARCHI_FOLD_RADICALS": "0", "ARCH_FOLD_RADICALS": "1"}))


class TestFoldMessages(unittest.TestCase):
    def test_fold_without_mutation(self):
        msgs = [
            {"role": "system", "content": "⼿⼀"},
            {"role": "user", "content": [{"type": "text", "text": "⻤"}, {"type": "image_url", "image_url": {"url": "x"}}]},
            {"role": "assistant", "content": "⼿"},
            {"role": "tool", "content": "⼿"},
            {"role": "developer", "content": "⼀"},
        ]
        orig = copy.deepcopy(msgs)
        out, n = rf.fold_messages_radicals(msgs, env={})
        self.assertEqual(msgs, orig)
        self.assertEqual(n, 5)
        self.assertEqual(out[0]["content"], "手一")
        self.assertEqual(out[1]["content"][0]["text"], "鬼")
        self.assertEqual(out[1]["content"][1], orig[1]["content"][1])
        self.assertEqual(out[2]["content"], "⼿")  # assistant history is left alone
        self.assertEqual(out[3]["content"], "手")
        self.assertEqual(out[4]["content"], "一")

    def test_plain_and_disabled_identical(self):
        msgs = [{"role": "user", "content": "日本語とEnglish Ａ１"}]
        out, n = rf.fold_messages_radicals(msgs, env={})
        self.assertEqual(n, 0)
        self.assertIs(out, msgs)
        msgs2 = [{"role": "user", "content": "⼿"}]
        out2, n2 = rf.fold_messages_radicals(msgs2, env={"ARCHI_FOLD_RADICALS": "0"})
        self.assertEqual(n2, 0)
        self.assertEqual(out2[0]["content"], "⼿")


if __name__ == "__main__":
    unittest.main()
