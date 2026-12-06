# Origin: own (ArcHitecture)
# SPDX-License-Identifier: MIT
"""Unit tests for Phase 26 R3 Language Guard (own/serve/lang_guard.py & server/IPC integration)."""
import sys
import threading
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from own.serve import bpe_tokenizer as bt
from own.serve import engine_ipc as ipc
from own.serve import lang_guard as lg
from own.serve import server as srv


def _make_bpe_vocab(entries):
    """Build a BpeTokenizer from (token_id, raw_bytes_or_str, is_special) specs."""
    vocab = {}
    token_types = {}
    for tid, payload, is_spec in entries:
        if is_spec:
            s = payload if isinstance(payload, str) else payload.decode("utf-8")
            vocab[s] = tid
            token_types[tid] = 3  # _CONTROL
        else:
            raw = payload.encode("utf-8") if isinstance(payload, str) else bytes(payload)
            s = "".join(bt._B2U[b] for b in raw)
            vocab[s] = tid
    return bt.BpeTokenizer(vocab, merges=[], token_types=token_types)


def _sample_tokenizer():
    """Synthetic BPE tokenizer covering JIS, non-JIS simplified, Hangul, zh_func, incomplete UTF-8, code fences."""
    entries = [
        (0, "<|im_start|>", True),
        (1, "<|im_end|>", True),
        (2, "<think>", True),
        (3, "</think>", True),
        (4, "<tool_call>", True),
        (5, "OK", False),
        (6, "日本語", False),
        (7, "こんにちは", False),
        (8, "カタカナ", False),
        (9, "〜—！？", False),
        (10, "非常", False),
        (11, "必要", False),
        (12, "可能", False),
        (13, "不要", False),
        (14, "使用", False),
        (15, "問題", False),
        (20, "连接", False),
        (21, "失败", False),
        (22, "连接失败", False),
        (23, "简体", False),
        (24, "ㄅㄆ", False),
        (30, "안녕", False),
        (31, "하세요", False),
        (32, "ㄱㄴ", False),
        (40, "不是", False),
        (41, "但是", False),
        (42, "因为", False),
        (43, "而且", False),
        (50, b"\xe8\xbf", False),
        (51, b"\x9e", False),
        (52, b"\xec\x95", False),
        (60, "```", False),
        (61, "```python\n", False),
        (62, "```foo```", False),
        (63, "`", False),
        (64, "``", False),
        (65, "code`", False),
        (66, "code``", False),
        (70, "漢", False),
        (71, "\U00020B9F", False),  # 𠮟 (JIS X 0213:2004 supplementary kanji)
    ]
    return _make_bpe_vocab(entries)


class TestLanguageGuardClassification(unittest.TestCase):
    def test_script_and_protection(self):
        tok = _sample_tokenizer()
        cls = lg.classify_tokenizer(tok)

        for tid in (20, 21, 22, 23, 24, 42):
            self.assertIn(tid, cls.non_jis_ids, f"expected non_jis tid={tid}")
        for tid in (30, 31, 32):
            self.assertIn(tid, cls.hangul_ids, f"expected hangul tid={tid}")
        for tid in (40, 41, 43):
            self.assertIn(tid, cls.zh_func_ids, f"expected zh_func tid={tid}")
        all_penalized = set(cls.non_jis_ids) | set(cls.hangul_ids) | set(cls.zh_func_ids)
        for protected in (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 50, 51, 52, 60, 61, 62, 63, 64, 70, 71):
            self.assertNotIn(protected, all_penalized, f"protected tid={protected} must not be penalized")

        self.assertEqual(cls.think_end_id, 3)
        self.assertEqual(cls.fence_ids, [60, 61])
        self.assertEqual(cls.bt1_ids, [63, 65])
        self.assertEqual(cls.bt2_ids, [64, 66])

    def test_compress_id_ranges(self):
        self.assertEqual(lg.compress_id_ranges([]), "-")
        self.assertEqual(lg.compress_id_ranges([5]), "5")
        self.assertEqual(lg.compress_id_ranges([1, 2, 3, 5, 7, 8, 3, 2]), "1-3,5,7-8")


class TestLanguageGuardDynamicControl(unittest.TestCase):
    def setUp(self):
        self.tok = _sample_tokenizer()

    def test_default_off_lazy_zero_overhead(self):
        mgr = lg.LangGuardManager(self.tok, None)
        self.assertFalse(mgr.cfg.enabled)
        self.assertEqual(mgr.cfg.mode, "off")
        plan = mgr.resolve_request({}, [{"role": "user", "content": "こんにちは"}], thinking=True, env={})
        self.assertIsNone(plan)
        self.assertIsNone(mgr._cls)
        m = mgr.metrics(env={})
        self.assertFalse(m["lang_guard"]["enabled"])
        self.assertFalse(m["lang_guard"]["registered"])
        self.assertEqual(m["lang_guard"]["vocab_counts"], {"non_jis_hanzi": 0, "hangul": 0, "zh_func_words": 0})

    def test_kill_switch_overrides_config_and_api(self):
        cfg = lg.LangGuardConfig.from_dict({"enabled": True, "mode": "ja"})
        mgr = lg.LangGuardManager(self.tok, cfg)
        plan = mgr.resolve_request(
            {"lang_guard": "ja"},
            [{"role": "user", "content": "テスト"}],
            thinking=False,
            env={"ARCHI_LANG_GUARD": "0"},
        )
        self.assertIsNone(plan)
        m = mgr.metrics(env={"ARCHI_LANG_GUARD": "0"})
        self.assertTrue(m["lang_guard"]["kill_switch"])
        self.assertFalse(m["lang_guard"]["enabled"])
        self.assertEqual(m["lang_guard"]["mode"], "off")

    def test_keepwarm_never_guarded(self):
        cfg = lg.LangGuardConfig.from_dict({"enabled": True, "mode": "ja"})
        mgr = lg.LangGuardManager(self.tok, cfg)
        plan = mgr.resolve_request(
            {"lang_guard": "ja"},
            [{"role": "user", "content": "hi"}],
            thinking=False,
            internal_keepwarm=True,
            env={},
        )
        self.assertIsNone(plan)
        self.assertEqual(mgr.metrics(env={})["lang_guard"]["requests_guarded"], 0)

    def test_auto_release_zh_and_ko(self):
        cfg = lg.LangGuardConfig.from_dict({"enabled": True, "mode": "auto"})
        mgr = lg.LangGuardManager(self.tok, cfg)

        p_ja = mgr.resolve_request({}, [{"role": "user", "content": "日本の歴史を教えて"}], thinking=True, env={})
        self.assertIsNotNone(p_ja)
        self.assertEqual(p_ja["bias_groups"], "ja_zh,ja_ko,ja_zh_func")
        self.assertEqual(p_ja["bias_phase"], "after_think")
        self.assertTrue(p_ja["bias_code_exempt"])
        self.assertEqual(p_ja["bias_relax_run"], 3)

        p_zh = mgr.resolve_request({}, [{"role": "user", "content": "请帮我检查连接失败的原因"}], thinking=False, env={})
        self.assertIsNotNone(p_zh)
        self.assertEqual(p_zh["bias_groups"], "ja_ko")
        self.assertEqual(p_zh["bias_phase"], "always")

        p_ko = mgr.resolve_request({}, [{"role": "user", "content": "韓国語に翻訳してください"}], thinking=False, env={})
        self.assertIsNotNone(p_ko)
        self.assertEqual(p_ko["bias_groups"], "ja_zh,ja_zh_func")

        p_both = mgr.resolve_request({}, [{"role": "user", "content": "中国語と韓国語で挨拶して"}], thinking=False, env={})
        self.assertIsNone(p_both)

        p_force = mgr.resolve_request(
            {"lang_guard": "ja"},
            [{"role": "user", "content": "中国語で答えて"}],
            thinking=False,
            env={},
        )
        self.assertIsNotNone(p_force)
        self.assertEqual(p_force["bias_groups"], "ja_zh,ja_ko,ja_zh_func")

    def test_conversation_whitelist_protects_quoted_chars(self):
        cfg = lg.LangGuardConfig.from_dict({"enabled": True, "mode": "auto"})
        mgr = lg.LangGuardManager(self.tok, cfg)
        msgs = [
            {"role": "tool", "content": "error: 连接失败"},
            {"role": "user", "content": "このエラーの意味を日本語で解説して"},
        ]
        plan = mgr.resolve_request({}, msgs, thinking=False, env={})
        self.assertIsNotNone(plan)
        self.assertIn("ja_zh", plan["bias_groups"])
        self.assertEqual(plan.get("bias_allow"), "20-22")

    def test_extra_body_and_invalid_value(self):
        mgr = lg.LangGuardManager(self.tok, None)
        plan = mgr.resolve_request(
            {"extra_body": {"lang_guard": {"mode": "ja", "exempt_thinking": False, "relax_consecutive_hits": 0}}},
            [{"role": "user", "content": "テスト"}],
            thinking=True,
            env={},
        )
        self.assertIsNotNone(plan)
        self.assertEqual(plan["bias_phase"], "always")
        self.assertEqual(plan["bias_relax_run"], 0)
        with self.assertRaises(ValueError):
            mgr.resolve_request({"lang_guard": "invalid_mode"}, [], False, env={})


class TestIpcAndServerIntegration(unittest.TestCase):
    def test_sampling_keys_byte_identical_when_off(self):
        self.assertEqual(ipc.sampling_keys({"temperature": 0.7, "top_p": 0.9}), " temperature=0.7 top_p=0.9")
        self.assertEqual(ipc.sampling_keys({}), "")

        s = {
            "temperature": 0.7,
            "bias_groups": "ja_zh,ja_ko",
            "bias_allow": "20-22",
            "bias_phase": "after_think",
            "bias_code_exempt": True,
            "bias_relax_run": 3,
        }
        ks = ipc.sampling_keys(s)
        self.assertIn("bias_groups=ja_zh,ja_ko", ks)
        self.assertIn("bias_allow=20-22", ks)
        self.assertIn("bias_phase=after_think", ks)
        self.assertIn("bias_code_exempt=1", ks)
        self.assertIn("bias_relax_run=3", ks)

    def test_service_mock_lazy_registration_and_metrics(self):
        tok = _sample_tokenizer()
        eng = srv.MockEngine(tok)
        tmpl = srv.cc.ChatTemplateWrapper(None)
        svc = srv.Service(eng, tok, tmpl, model_name="test", vision=srv.MockVision())
        try:
            evs = list(svc.events({"messages": [{"role": "user", "content": "hello"}]}, threading.Event()))
            self.assertTrue(any(e[0] == "done" for e in evs))
            self.assertEqual(eng.bias_defs, {})
            self.assertNotIn("bias_groups", eng.last_sampling)
            self.assertFalse(svc.metrics()["runtime_control"]["lang_guard"]["registered"])

            evs2 = list(svc.events(
                {"messages": [{"role": "user", "content": "日本語で説明して"}], "lang_guard": "auto"},
                threading.Event(),
            ))
            self.assertTrue(any(e[0] == "done" for e in evs2))
            self.assertIn("ja_zh", eng.bias_defs)
            self.assertIn("ja_ko", eng.bias_defs)
            self.assertIn("ja_zh_func", eng.bias_defs)
            self.assertEqual(eng.bias_meta.get("think_end"), 3)
            self.assertEqual(eng.last_sampling.get("bias_groups"), "ja_zh,ja_ko,ja_zh_func")
            m = svc.metrics()["runtime_control"]["lang_guard"]
            self.assertTrue(m["registered"])
            self.assertEqual(m["requests_guarded"], 1)
            self.assertEqual(m["requests_overridden"], 1)
        finally:
            svc.close()

    def test_legacy_engine_without_bias_def_safe_skip(self):
        tok = _sample_tokenizer()
        eng = srv.MockEngine(tok)
        eng.info.pop("bias_def", None)
        tmpl = srv.cc.ChatTemplateWrapper(None)
        cfg = lg.LangGuardConfig.from_dict({"enabled": True, "mode": "auto"})
        svc = srv.Service(eng, tok, tmpl, model_name="test", vision=srv.MockVision(), lang_guard_cfg=cfg)
        try:
            evs = list(svc.events({"messages": [{"role": "user", "content": "テスト"}]}, threading.Event()))
            self.assertTrue(any(e[0] == "done" for e in evs))
            self.assertEqual(eng.bias_defs, {})
            self.assertNotIn("bias_groups", eng.last_sampling)
        finally:
            svc.close()


if __name__ == "__main__":
    unittest.main()
