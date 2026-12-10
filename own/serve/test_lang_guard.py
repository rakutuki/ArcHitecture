# Origin: own (ArcHitecture)
# SPDX-License-Identifier: MIT
"""Unit tests for Phase 26 R3 Language Guard (own/serve/lang_guard.py & server/IPC integration)."""
import io
import sys
import tempfile
import threading
import unittest
from contextlib import redirect_stderr
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from own.serve import bpe_tokenizer as bt
from own.serve import chat_codec as cc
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

        # pure Chinese prompt (no kana): auto mode skips the guard entirely
        p_zh = mgr.resolve_request({}, [{"role": "user", "content": "请帮我检查连接失败的原因"}], thinking=False, env={})
        self.assertIsNone(p_zh)
        p_zh_ja = mgr.resolve_request({}, [{"role": "user", "content": "中国語で答えて"}], thinking=False, env={})
        self.assertIsNotNone(p_zh_ja)
        self.assertEqual(p_zh_ja["bias_groups"], "ja_ko")
        self.assertEqual(p_zh_ja["bias_phase"], "always")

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


def _ext_tokenizer():
    """Sample vocab plus Cyrillic / Thai / U+FFFD / bare-lowercase-ASCII / Japanese-ending tokens."""
    entries = [
        (0, "<|im_start|>", True), (1, "<|im_end|>", True), (2, "<think>", True), (3, "</think>", True),
        (6, "日本語", False), (7, "こんにちは", False), (8, "カタカナ", False),
        (20, "连接", False), (30, "안녕", False), (40, "不是", False),
        (80, "привет", False), (81, "สวัสดี", False), (82, "αβγ", False),
        (83, b"\xef\xbf\xbd", False),
        (90, "tranet", False), (91, "ework", False), (92, "its", False), (93, " its", False),
        (94, "Its", False), (95, "1abc", False), (96, "OK", False),
        (97, "。", False), (98, "ですね", False), (99, "abc", False),
    ]
    return _make_bpe_vocab(entries)


class TestNewVocabClassification(unittest.TestCase):
    def test_new_flags(self):
        cls = lg.classify_tokenizer(_ext_tokenizer())
        self.assertEqual(cls.think_start_id, 2)
        self.assertEqual(cls.think_end_id, 3)
        self.assertEqual(cls.other_foreign_ids, [80, 81, 82])
        self.assertEqual(cls.broken_fffd_ids, [83])
        self.assertEqual(cls.bare_lower_ascii_ids, [90, 91, 92, 99])
        for tid in (6, 7, 8, 98):
            self.assertIn(tid, cls.ends_ja_ids)
        for tid in (30, 90, 93, 96, 97):  # 20/40 end in JIS kanji, so they do count
            self.assertNotIn(tid, cls.ends_ja_ids)
        self.assertEqual(cls.bare_lower_ascii_ranges, "90-92,99")
        self.assertEqual(cls.counts_ext()["other_foreign"], 3)

    def test_incomplete_utf8_and_specials_stay_protected(self):
        tok = _sample_tokenizer()
        cls = lg.classify_tokenizer(tok)
        for tid in (0, 1, 2, 3, 4, 50, 51, 52):
            self.assertNotIn(tid, cls.bare_lower_ascii_ids)
            self.assertNotIn(tid, cls.broken_fffd_ids)
            self.assertNotIn(tid, cls.other_foreign_ids)


def _msgs(txt):
    return [{"role": "user", "content": txt}]


class TestAutoModeIntent(unittest.TestCase):
    def setUp(self):
        self.tok = _ext_tokenizer()
        self.mgr = lg.LangGuardManager(self.tok, lg.LangGuardConfig.from_dict({"enabled": True, "mode": "auto"}))

    def plan(self, txt, **kw):
        return self.mgr.resolve_request({}, _msgs(txt), thinking=False, env={}, **kw)

    def test_skips_non_japanese_prompts(self):
        for txt in ("Please explain how the TCP handshake works.", "请帮我检查连接失败的原因",
                    "한국어로 설명해 주세요", "def f(x):\n    return x + 1", ""):
            self.assertIsNone(self.plan(txt), txt)
        self.assertEqual(self.mgr.metrics(env={})["lang_guard"]["requests_guarded"], 0)

    def test_topical_mentions_do_not_release(self):
        for txt in ("中国の古典について教えて", "韓国のニュースを要約して", "中国語の歴史を日本語で教えて"):
            p = self.plan(txt)
            self.assertIsNotNone(p, txt)
            self.assertIn("ja_zh", p["bias_groups"], txt)
            self.assertIn("ja_ko", p["bias_groups"], txt)

    def test_output_intent_releases(self):
        p = self.plan("韓国語に翻訳して")
        self.assertIn("ja_zh", p["bias_groups"])
        self.assertNotIn("ja_ko", p["bias_groups"])
        p = self.plan("中国語で答えて")
        self.assertNotIn("ja_zh", p["bias_groups"])
        self.assertIn("ja_ko", p["bias_groups"])
        p = self.plan("ロシア語で書いて")
        self.assertNotIn("ja_other", p["bias_groups"])
        self.assertIn("ja_zh", p["bias_groups"])
        self.assertIn("ja_fffd", p["bias_groups"])  # broken U+FFFD stays guarded whatever the language
        self.assertIsNone(self.plan("英語で回答して"))
        self.assertIsNone(self.plan("これを in English で説明して"))

    def test_all_released_keeps_fffd(self):
        p = self.plan("中国語と韓国語とロシア語で挨拶して")
        self.assertIsNotNone(p)
        self.assertEqual(p["bias_groups"], "ja_fffd")


class TestModesAndPenalties(unittest.TestCase):
    def setUp(self):
        self.tok = _ext_tokenizer()

    def _plan(self, mode, req=None, **kw):
        mgr = lg.LangGuardManager(self.tok, lg.LangGuardConfig.from_dict({"enabled": True, "mode": mode}))
        return mgr.resolve_request(req or {}, _msgs("日本語で説明して"), thinking=False, env={},
                                   engine_supports_ctx=True, **kw)

    def test_soft_defaults(self):
        for mode in ("ja", "ja-soft", "auto"):
            p = self._plan(mode)
            self.assertEqual(p["bias_groups"], "ja_zh,ja_ko,ja_zh_func,ja_other,ja_fffd", mode)
            self.assertEqual(p["bias_ctx_pen"], "-3")

    def test_hard_penalties_finite(self):
        p = self._plan("ja-hard")
        self.assertEqual(p["bias_groups"],
                         "ja_zh:-100,ja_ko:-100,ja_zh_func:-6,ja_other:-100,ja_fffd:-100")
        self.assertEqual(p["bias_ctx_pen"], "-4.5")
        self.assertNotIn("inf", str(p))

    def test_hard_respects_explicit_override(self):
        p = self._plan("ja-hard", {"lang_guard": {"penalty_non_jis": -8, "penalty_bare_lower_ascii": -2}})
        self.assertIn("ja_zh:-8", p["bias_groups"])
        self.assertEqual(p["bias_ctx_pen"], "-2")

    def test_default_config_penalties(self):
        c = lg.LangGuardConfig()
        self.assertEqual((c.penalty_non_jis, c.penalty_hangul, c.penalty_other_foreign), (-5.0, -5.0, -4.5))
        self.assertEqual((c.penalty_broken_fffd, c.penalty_zh_func, c.penalty_bare_lower_ascii), (-10.0, -3.5, -3.0))

    def test_ctx_gating(self):
        mgr = lg.LangGuardManager(self.tok, lg.LangGuardConfig.from_dict({"enabled": True, "mode": "ja-soft"}))
        m = _msgs("日本語")
        self.assertNotIn("bias_ctx_pen", mgr.resolve_request({}, m, False, env={}))
        self.assertNotIn("bias_ctx_pen", mgr.resolve_request({}, m, False, env={}, structured_json=True,
                                                             engine_supports_ctx=True))
        self.assertIn("bias_ctx_pen", mgr.resolve_request({}, m, False, env={}, engine_supports_ctx=True))

    def test_prompt_ids_exemption(self):
        mgr = lg.LangGuardManager(self.tok, lg.LangGuardConfig.from_dict({"enabled": True, "mode": "ja-soft"}))
        p = mgr.resolve_request({}, _msgs("日本語"), False, env={}, prompt_ids=[6, 20, 80, 90, 92, 96],
                                engine_supports_ctx=True)
        self.assertEqual(p["bias_allow"], "20,80,90,92")
        # without the engine ctx support bare ASCII tokens are not penalized, hence not exempted
        p = mgr.resolve_request({}, _msgs("日本語"), False, env={}, prompt_ids=[20, 90])
        self.assertEqual(p["bias_allow"], "20")


class TestEnvControl(unittest.TestCase):
    def setUp(self):
        self.tok = _ext_tokenizer()

    def test_kill_switch_variants(self):
        for key in ("ARCHI_LANG_GUARD", "ARCH_LANG_GUARD"):
            self.assertTrue(lg.is_kill_switched({key: "off"}))
            self.assertFalse(lg.is_kill_switched({key: "ja-hard"}))
        mgr = lg.LangGuardManager(self.tok, lg.LangGuardConfig.from_dict({"enabled": True, "mode": "ja-hard"}))
        self.assertIsNone(mgr.resolve_request({}, _msgs("日本語"), False, env={"ARCH_LANG_GUARD": "0"}))

    def test_env_default_mode(self):
        mgr = lg.LangGuardManager(self.tok, None)
        for key in ("ARCHI_LANG_GUARD", "ARCH_LANG_GUARD"):
            p = mgr.resolve_request({}, _msgs("日本語"), False, env={key: "ja-hard"})
            self.assertIn("ja_zh:-100", p["bias_groups"])
            self.assertEqual(mgr.metrics(env={key: "auto"})["lang_guard"]["mode"], "auto")
        self.assertIsNone(mgr.resolve_request({}, _msgs("日本語"), False, env={"ARCHI_LANG_GUARD": "bogus"}))
        # an explicit config mode wins over the environment default
        mgr2 = lg.LangGuardManager(self.tok, lg.LangGuardConfig.from_dict({"enabled": True, "mode": "ja-soft"}))
        p = mgr2.resolve_request({}, _msgs("日本語"), False, env={"ARCHI_LANG_GUARD": "ja-hard"})
        self.assertNotIn("-100", p["bias_groups"])

    def test_debug_logging(self):
        mgr = lg.LangGuardManager(self.tok, lg.LangGuardConfig.from_dict({"enabled": True, "mode": "ja"}))
        buf = io.StringIO()
        with redirect_stderr(buf):
            mgr.resolve_request({}, _msgs("日本語"), False, env={"ARCHI_LANG_GUARD_DEBUG": "1"})
        self.assertIn("[lang_guard]", buf.getvalue())
        buf = io.StringIO()
        with redirect_stderr(buf):
            mgr.resolve_request({}, _msgs("日本語"), False, env={})
        self.assertEqual(buf.getvalue(), "")


class TestEngineCompat(unittest.TestCase):
    def test_sampling_keys_ctx(self):
        self.assertEqual(ipc.sampling_keys({"temperature": 0.7}), " temperature=0.7")
        ks = ipc.sampling_keys({"bias_groups": "ja_zh", "bias_ctx_pen": "-3", "bias_phase": "always"})
        self.assertIn("bias_groups=ja_zh", ks)
        self.assertIn("bias_ctx_pen=-3", ks)
        self.assertNotIn("bias_ctx_pen", ipc.sampling_keys({"bias_groups": "ja_zh"}))

    def _svc(self, eng):
        tok = _ext_tokenizer()
        return srv.Service(eng, tok, srv.cc.ChatTemplateWrapper(None), model_name="t", vision=srv.MockVision()), tok

    def test_legacy_engine_gets_old_meta_only(self):
        eng = srv.MockEngine(_ext_tokenizer())
        svc, _ = self._svc(eng)
        try:
            list(svc.events({"messages": _msgs("日本語で説明して"), "lang_guard": "ja"}, threading.Event()))
            self.assertEqual(set(eng.bias_defs), {"ja_zh", "ja_ko", "ja_zh_func", "ja_other", "ja_fffd"})
            self.assertEqual(set(eng.bias_meta), {"think_end", "fence", "bt1", "bt2"})
            self.assertIsNone(eng.bias_ctx)
            self.assertNotIn("bias_ctx_pen", eng.last_sampling)
        finally:
            svc.close()

    def test_q4_engine_gets_ctx(self):
        eng = srv.MockEngine(_ext_tokenizer(), bias_ctx=True)
        svc, _ = self._svc(eng)
        try:
            list(svc.events({"messages": _msgs("日本語で説明して"), "lang_guard": "ja"}, threading.Event()))
            self.assertEqual(eng.bias_meta["think_start"], 2)
            self.assertIn("ends_ja", eng.bias_meta)
            self.assertEqual(eng.bias_ctx, (-3.0, "90-92,99"))
            self.assertEqual(eng.last_sampling["bias_ctx_pen"], "-3")
            self.assertNotIn("presence_penalty_forced", eng.last_sampling)
            self.assertIsNone(eng.last_sampling.get("presence_penalty"))
            # structured JSON output never gets the ctx penalty
            list(svc.events({"messages": _msgs("日本語で説明して"), "lang_guard": "ja",
                             "response_format": {"type": "json_object"}}, threading.Event()))
            self.assertNotIn("bias_ctx_pen", eng.last_sampling)
            m = svc.metrics()["runtime_control"]["lang_guard"]
            self.assertIn("radical_fold_enabled", m)
            self.assertIn("radicals_folded", m)
        finally:
            svc.close()

    def test_radicals_folded_into_prompt_and_counter(self):
        eng = srv.MockEngine(_ext_tokenizer())
        svc, _ = self._svc(eng)
        try:
            list(svc.events({"messages": _msgs("⼿⼀")}, threading.Event()))
            self.assertEqual(svc.metrics()["runtime_control"]["lang_guard"]["radicals_folded"], 2)
        finally:
            svc.close()

    def test_presence_penalty_only_when_user_sends(self):
        eng = srv.MockEngine(_ext_tokenizer(), bias_ctx=True)
        svc, _ = self._svc(eng)
        try:
            list(svc.events({"messages": _msgs("日本語で説明して"), "lang_guard": "ja-hard"}, threading.Event()))
            self.assertIsNone(eng.last_sampling.get("presence_penalty"))
            list(svc.events({"messages": _msgs("日本語で説明して"), "presence_penalty": 0.5}, threading.Event()))
            self.assertEqual(eng.last_sampling.get("presence_penalty"), 0.5)
        finally:
            svc.close()


try:
    import jinja2  # noqa: F401
    HAVE_JINJA = True
except ImportError:
    HAVE_JINJA = False

QWEN4_LIKE = """{%- set effort = reasoning_effort if (reasoning_effort is defined and reasoning_effort) else ('off' if (enable_thinking is defined and enable_thinking is false) else 'medium') -%}
{%- if effort not in ['off', 'low', 'medium', 'high'] -%}{{ raise_exception('bad effort') }}{%- endif -%}
{%- for m in messages %}
{{- '<|im_start|>' + m.role + '\\n' }}
{%- if m.role == 'assistant' -%}{%- generation -%}{{ m.content }}{%- endgeneration -%}{%- else -%}{{ m.content }}{%- endif -%}
{{- '<|im_end|>\\n' }}
{%- endfor %}
{%- if add_generation_prompt %}
{{- '<|im_start|>assistant\\n' }}
{%- if effort == 'off' -%}{{ '<think></think>' }}{%- else -%}{{ '<think>\\n' }}{%- endif -%}
{%- endif %}
"""

QWEN38_LIKE = """{%- for m in messages %}
{{- '<|im_start|>' + m.role + '\\n' + m.content + '<|im_end|>\\n' }}
{%- endfor %}
{%- if add_generation_prompt %}
{{- '<|im_start|>assistant\\n' }}
{%- if enable_thinking is defined and enable_thinking is false -%}{{ '<think>\\n\\n</think>\\n\\n' }}{%- else -%}{{ '<think>\\n' }}{%- endif -%}
{%- endif %}
"""


def _tmpl_from(src):
    d = tempfile.mkdtemp()
    Path(d, "chat_template.jinja").write_text(src, encoding="utf-8")
    return cc.ChatTemplateWrapper(d)


@unittest.skipUnless(HAVE_JINJA, "jinja2 not installed")
class TestTemplates(unittest.TestCase):
    MSGS = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"},
            {"role": "user", "content": "again"}]

    def test_qwen4_generation_tag_compiles(self):
        t = _tmpl_from(QWEN4_LIKE)
        self.assertIsNotNone(t.template)
        self.assertTrue(t._supports_effort_off)
        self.assertTrue(t._src_has_reasoning_effort)
        out = t.render(self.MSGS, None, True, None, reasoning_effort="off")
        self.assertIn("<|im_start|>assistant\nyo<|im_end|>", out)
        self.assertTrue(out.endswith("<|im_start|>assistant\n<think></think>"))
        self.assertTrue(t.render(self.MSGS, None, True, None, reasoning_effort="low").endswith("assistant\n<think>\n"))
        self.assertTrue(t.render(self.MSGS, None, True, False).endswith("<think></think>"))
        self.assertTrue(t.render(self.MSGS, None, True, None).endswith("<think>\n"))

    def test_qwen38_template_handles_effort_off(self):
        t = _tmpl_from(QWEN38_LIKE)
        self.assertFalse(t._supports_effort_off)
        out = t.render(self.MSGS, None, True, None, reasoning_effort="off")
        self.assertTrue(out.endswith("<think>\n\n</think>\n\n"))
        self.assertEqual(out, t.render(self.MSGS, None, True, False))
        # None-valued optional kwargs are dropped; other efforts are ignored by a template that does not know them
        self.assertEqual(t.render(self.MSGS, None, True, None, reasoning_effort=None, preserve_thinking=None),
                         t.render(self.MSGS, None, True, None))
        self.assertTrue(t.render(self.MSGS, None, True, None, reasoning_effort="high").endswith("<think>\n"))

    def test_broken_template_warns(self):
        buf = io.StringIO()
        with redirect_stderr(buf):
            t = _tmpl_from("{% unknown_tag %}")
        self.assertIsNone(t.template)
        self.assertIn("failed to compile", buf.getvalue())


class TestStrayThinkClose(unittest.TestCase):
    def _run(self, chunks, thinking=False):
        p = cc.IncrementalOutputParser(thinking=thinking)
        ev = []
        for c in chunks:
            ev += p.feed(c)
        ev += p.finish()
        return "".join(t for k, t in ev if k == "content"), "".join(t for k, t in ev if k == "reasoning")

    def test_strips_stray_leading_close(self):
        self.assertEqual(self._run(["</think>\n\nHello"])[0], "Hello")
        self.assertEqual(self._run(["</th", "ink>", "\n\nHello"])[0], "Hello")
        self.assertEqual(self._run(["\n</think>Hello"])[0], "Hello")

    def test_keeps_mid_text_mention(self):
        self.assertEqual(self._run(["Use the </think> tag to close."])[0], "Use the </think> tag to close.")
        self.assertEqual(self._run(["Hello ", "</think> world"])[0], "Hello </think> world")

    def test_thinking_mode_unchanged(self):
        content, reasoning = self._run(["plan</think>\n\nAnswer"], thinking=True)
        self.assertEqual((content, reasoning), ("Answer", "plan"))


if __name__ == "__main__":
    unittest.main()
