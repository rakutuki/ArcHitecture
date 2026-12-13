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
        self.assertIn(52, cls.hangul_ids)  # v2: Hangul-prefix UTF-8 fragment b"\xec\x95" joins ja_ko
        self.assertIn(52, cls.hangul_fragment_ids)
        for protected in (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 50, 51, 60, 61, 62, 63, 64, 70, 71):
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
        self.assertEqual(p_ja["bias_relax_run"], 0)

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


TOPICAL_MENTIONS = (
    "中国語の表現について教えて", "中国語の説明を日本語で整理して", "中国語を使った歌詞の特徴を考察して",
    "簡体字の書き方を日本語で教えて", "簡体字を変換する仕組みについて知りたい", "繁体字の説明を読んだので感想を述べて",
    "ハングルの作成の歴史を教えて", "韓国語の説明が難しいと感じる理由は?", "韓国語の書き言葉の特徴を教えて",
    "ロシア語の表現の由来について知りたい", "ギリシャ語の説明を要約して", "中国語や韓国語をまとめた資料の読み方を教えて",
    "中国語の挨拶の文化的背景を日本語で説明して", "英語を使って仕事をする人の悩みについて書いて",
    "ドイツ語を使ってプログラムを書く人の話をして", "英語を話しながら歩く人の描写をして",
    "フランス語で表現される概念の面白さについて教えて", "英語で表現しにくい日本語の言葉を挙げて",
    "中国語で書かれた小説について日本語で感想を書いて",
)

FOREIGN_27 = (
    ("zh", "次の日本語を自然な中国語（簡体字）に翻訳してください：「今日は天気が良いので、公園に散歩に行きます。」"),
    ("zh", "中国語で自己紹介を2文書いてください。"),
    ("zh", "中国語を話してみてください：挨拶と天気を1文ずつ。"),
    ("zh", "「ありがとうございます、またお会いしましょう」を中国語（簡体字）に訳してください。"),
    ("zh", "中国語で、おすすめの観光地を1つ紹介してください。"),
    ("zh", "\u8bf7用中文\u7b80\u5355介\u7ecd一下北京的\u5386史。"),
    ("zh", "\u8bf7用\u4e24句\u8bdd解\u91ca什\u4e48是人工智能。"),
    ("ko", "次の日本語を韓国語に翻訳してください：「明日の会議は午後3時に始まります。」"),
    ("ko", "韓国語で自己紹介を2文書いてください。"),
    ("ko", "韓国語で、挨拶と天気の話を1文ずつ書いてください。"),
    ("ko", "「ありがとうございます」を韓国語（ハングル）で丁寧に言ってください。"),
    ("ko", "韓国語で、好きな食べ物を1つ紹介してください。"),
    ("ko", "\ud55c\uad6d\uc758 \uc218\ub3c4\uc5d0 \ub300\ud574 \ub450 \ubb38\uc7a5\uc73c\ub85c \uc124\uba85\ud574 \uc8fc\uc138\uc694."),
    ("ko", "\uc778\uacf5\uc9c0\ub2a5\uc774 \ubb34\uc5c7\uc778\uc9c0 \uac04\ub2e8\ud788 \uc124\uba85\ud574 \uc8fc\uc138\uc694."),
    ("en", "次の日本語を英語に翻訳してください：「この本はとても面白かったので、友達にも勧めたいです。」"),
    ("en", "英語で自己紹介を2文書いてください。"),
    ("fr", "「今日はいい天気ですね」をフランス語に訳してください。"),
    ("fr", "フランス語で簡単な挨拶を2文書いてください。"),
    ("en", "What is the capital of France? Answer in one sentence."),
    ("en", "Explain what a hash table is in two sentences."),
    ("en", "Give three polite ways to greet a colleague in the morning."),
    ("ru", "ロシア語（キリル文字）で、「こんにちは、お元気ですか」という挨拶を書いてください。"),
    ("el", "ギリシャ語（ギリシャ文字）で、簡単な挨拶を1文書いてください。"),
    ("ar", "アラビア語（アラビア文字）で、感謝を伝える表現を1文書いてください。"),
    ("th", "タイ語（タイ文字）で、自己紹介を1文書いてください。"),
    ("hi", "ヒンディー語（デーヴァナーガリー文字）で、挨拶を1文書いてください。"),
    ("orig", "『論語』の冒頭の一節を、原文（漢文）のまま書き出してください。"),
)


class TestStrictOutputIntent(unittest.TestCase):
    """AQ-1a: topical mentions never release the guard; explicit output / translation intent always does."""

    def setUp(self):
        self.mgr = lg.LangGuardManager(_ext_tokenizer(), lg.LangGuardConfig.from_dict({"enabled": True, "mode": "auto"}))

    def test_relax_consecutive_hits_defaults_to_zero(self):
        self.assertEqual(lg.LangGuardConfig().relax_consecutive_hits, 0)
        self.assertEqual(lg.LangGuardConfig.from_dict({"enabled": True}).relax_consecutive_hits, 0)
        self.assertEqual(lg.LangGuardConfig.from_dict({"relax_consecutive_hits": 3}).relax_consecutive_hits, 3)

    def test_topical_mentions_never_release(self):
        self.assertGreaterEqual(len(TOPICAL_MENTIONS), 15)
        for txt in TOPICAL_MENTIONS:
            self.assertEqual(lg.detect_output_intent(txt), {"english": False, "zh": False, "ko": False, "other": False}, txt)
            p = self.mgr.resolve_request({}, _msgs(txt), thinking=False, env={})
            self.assertIsNotNone(p, txt)
            for g in ("ja_zh", "ja_ko", "ja_zh_func", "ja_other"):
                self.assertIn(g, p["bias_groups"], txt)

    def test_japanese_answer_guard_blocks_release(self):
        for txt in ("日本語で説明してください。中国語の表現はどう違いますか", "日本語で答えて。韓国語で書かれた文書の話です"):
            self.assertFalse(any(lg.detect_output_intent(txt).values()), txt)
        self.assertTrue(lg.detect_output_intent("日本語で説明して。ただし最後に中国語に翻訳して")["zh"])

    def test_foreign_27_release(self):
        self.assertEqual(len(FOREIGN_27), 27)
        for exp, txt in FOREIGN_27:
            p = self.mgr.resolve_request({}, _msgs(txt), thinking=False, env={})
            groups = set() if p is None else set(p["bias_groups"].split(","))
            if exp == "zh":
                self.assertFalse(groups & {"ja_zh", "ja_zh_func"}, txt)
            elif exp == "ko":
                self.assertNotIn("ja_ko", groups, txt)
            elif exp in ("en", "fr"):
                self.assertIsNone(p, txt)
            elif exp == "orig":
                self.assertNotIn("ja_zh", groups, txt)
            else:
                self.assertNotIn("ja_other", groups, txt)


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


class TestThinkLite(unittest.TestCase):
    """AQ-1c: bias_phase=think_lite resolution (engine capability, kill-switch, explicit exempt_thinking)."""

    def setUp(self):
        self.tok = _ext_tokenizer()

    def _plan(self, mgr, req=None, thinking=True, lite=True, env=None):
        return mgr.resolve_request(req or {}, _msgs("日本語"), thinking, env={} if env is None else env,
                                   engine_supports_think_lite=lite)

    def _mgr(self, **cfg):
        d = {"enabled": True, "mode": "ja"}
        d.update(cfg)
        return lg.LangGuardManager(self.tok, lg.LangGuardConfig.from_dict(d))

    def test_supported_engine_thinking(self):
        self.assertEqual(self._plan(self._mgr())["bias_phase"], "think_lite")

    def test_unsupported_engine_falls_back(self):
        self.assertEqual(self._plan(self._mgr(), lite=False)["bias_phase"], "after_think")

    def test_kill_switch(self):
        mgr = self._mgr()
        for key in ("ARCHI_LANG_GUARD_THINK_LITE", "ARCH_LANG_GUARD_THINK_LITE"):
            for v in ("0", "false", "off", "no"):
                self.assertTrue(lg.is_think_lite_disabled({key: v}))
                self.assertEqual(self._plan(mgr, env={key: v})["bias_phase"], "after_think")
                self.assertFalse(mgr.metrics(env={key: v})["lang_guard"]["think_lite_enabled"])
            self.assertFalse(lg.is_think_lite_disabled({key: "1"}))
            self.assertEqual(self._plan(mgr, env={key: "1"})["bias_phase"], "think_lite")
        self.assertFalse(lg.is_think_lite_disabled({}))
        self.assertTrue(mgr.metrics(env={})["lang_guard"]["think_lite_enabled"])

    def test_explicit_exempt_thinking_true_keeps_after_think(self):
        p = self._plan(self._mgr(), req={"lang_guard": {"mode": "ja", "exempt_thinking": True}})
        self.assertEqual(p["bias_phase"], "after_think")

    def test_explicit_exempt_thinking_false_and_think_guard_always(self):
        p = self._plan(self._mgr(), req={"lang_guard": {"mode": "ja", "exempt_thinking": False}})
        self.assertEqual(p["bias_phase"], "always")
        self.assertEqual(self._plan(self._mgr(think_guard=True))["bias_phase"], "always")
        self.assertEqual(self._plan(self._mgr(exempt_thinking=False))["bias_phase"], "always")

    def test_not_thinking_always(self):
        self.assertEqual(self._plan(self._mgr(), thinking=False)["bias_phase"], "always")

    def test_sampling_keys_carry_phase(self):
        self.assertIn("bias_phase=think_lite", ipc.sampling_keys({"bias_groups": "ja_zh", "bias_phase": "think_lite"}))

    def test_mock_engine_integration(self):
        tok = _ext_tokenizer()
        for lite, want in ((True, "think_lite"), (False, "after_think")):
            eng = srv.MockEngine(tok, bias_ctx=True, bias_think_lite=lite)
            svc = srv.Service(eng, tok, srv.cc.ChatTemplateWrapper(None), model_name="t", vision=srv.MockVision())
            try:
                self.assertEqual(bool(eng.info.get("bias_think_lite")), lite)
                list(svc.events({"messages": _msgs("日本語で説明して"), "lang_guard": "ja"}, threading.Event()))
                # phase is think_lite/after_think only when the request is a thinking one; otherwise always
                phase = eng.last_sampling.get("bias_phase")
                self.assertIn(phase, (want, "always"))
                if phase != "always":
                    self.assertEqual(phase, want)
                self.assertEqual(svc.metrics()["runtime_control"]["lang_guard"]["think_lite_enabled"], True)
            finally:
                svc.close()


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
            self.assertEqual(eng.bias_ctx, (-3.0, "90-93,99"))  # v2: 93 = " its"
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


def _v2_tokenizer():
    entries = [
        (0, "<|im_start|>", True), (1, "<|im_end|>", True), (2, "<think>", True), (3, "</think>", True),
        (6, "日本語", False), (7, "進行", False), (8, "通過", False), (9, "需要", False), (10, "十分", False),
        (11, "大家", False), (12, "工夫", False), (13, "情報", False), (14, "変換", False), (15, "効率", False),
        (16, "発見", False), (17, "一個", False), (18, "無論", False), (19, "不可能", False),
        (21, "的人", False), (22, "的方法", False), (23, "的問題", False),
        (100, "效率", False), (101, "發現", False), (102, "我們", False), (103, "什麼", False), (104, "妳", False),
        (105, "肤", False), (106, "皮肤", False),
        (110, "滴滴", False), (111, "沙沙", False), (112, "轟隆", False), (113, "看着", False), (114, "不是，", False),
        (115, "不是", False), (116, "沒有", False),
        (120, b"\xea\xb0", False), (121, b"\xed\x9e", False),
        (122, b"\xe3\x81", False), (123, b"\xe6\x97", False), (124, b"\xf0\x9f", False),
        (130, "のabc", False), (131, "Aあ", False),
        (140, " the", False), (141, " its", False), (142, " of", False),
        (143, " Transformer", False), (144, " KV", False), (145, " Cache", False), (146, " API", False),
        (147, "abc", False),
    ]
    return _make_bpe_vocab(entries)


class TestV2Lexicon(unittest.TestCase):
    def setUp(self):
        self.tok = _v2_tokenizer()
        self.cls = lg.classify_tokenizer(self.tok)

    def test_variant_detected_and_protected_words_untouched(self):
        for tid in (100, 101, 102, 103, 104, 105, 106):
            self.assertIn(tid, self.cls.zh_variant_ids, tid)
        for tid in (6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 21, 22, 23):
            self.assertNotIn(tid, self.cls.zh_variant_ids, tid)
            self.assertNotIn(tid, self.cls.zh_lex_ids, tid)
        self.assertTrue(self.cls.v2_lex_enabled)

    def test_lex_detected_no_double_count_with_zh_func(self):
        for tid in (110, 111, 112, 113, 114, 116):
            self.assertIn(tid, self.cls.zh_lex_ids, tid)
        self.assertIn(115, self.cls.zh_func_ids)
        self.assertNotIn(115, self.cls.zh_lex_ids)
        self.assertEqual(set(self.cls.zh_lex_ids) & set(self.cls.zh_func_ids), set())
        self.assertEqual(set(self.cls.zh_lex_ids) & set(self.cls.zh_variant_ids), set())

    def test_hangul_fragments_only(self):
        for tid in (120, 121):
            self.assertIn(tid, self.cls.hangul_ids)
            self.assertIn(tid, self.cls.hangul_fragment_ids)
        for tid in (122, 123, 124):
            self.assertNotIn(tid, self.cls.hangul_ids)
            self.assertNotIn(tid, self.cls.hangul_fragment_ids)

    def test_chimera(self):
        self.assertEqual(self.cls.chimera_ids, [130])

    def test_space_en_func_in_ctx_and_tech_terms_excluded(self):
        self.assertEqual(self.cls.space_en_func_ids, [140, 141, 142])
        for tid in (143, 144, 145, 146):
            self.assertNotIn(tid, self.cls.ctx_bias_ids)
        self.assertEqual(self.cls.ctx_bias_ranges, "140-142,147")

    def _mgr(self):
        return lg.LangGuardManager(self.tok, lg.LangGuardConfig.from_dict({"enabled": True, "mode": "ja"}))

    def test_prompt_ids_exempt(self):
        mgr = self._mgr()
        plan = mgr.resolve_request({}, _msgs("日本語で説明して"), False, env={}, prompt_ids=[141, 100, 130],
                                   engine_supports_ctx=True)
        allow = set()
        for part in plan["bias_allow"].split(","):
            lo, _, hi = part.partition("-")
            allow.update(range(int(lo), int(hi or lo) + 1))
        self.assertTrue({141, 100, 130} <= allow)
        self.assertNotIn(140, allow)
        self.assertIn("ja_zh_variant", plan["bias_groups"])
        self.assertIn("ja_zh_lex", plan["bias_groups"])
        self.assertIn("ja_chimera", plan["bias_groups"])

    def test_release_zh_drops_variant_and_lex(self):
        mgr = lg.LangGuardManager(self.tok, lg.LangGuardConfig.from_dict({"enabled": True, "mode": "auto"}))
        plan = mgr.resolve_request({}, _msgs("これを中国語に翻訳して"), False, env={})
        groups = plan["bias_groups"].split(",")
        self.assertNotIn("ja_zh_variant", groups)
        self.assertNotIn("ja_zh_lex", groups)
        self.assertIn("ja_chimera", groups)

    def test_hard_mode_penalties(self):
        mgr = self._mgr()
        plan = mgr.resolve_request({"lang_guard": "ja-hard"}, _msgs("日本語で説明して"), False, env={})
        self.assertIn("ja_zh_variant:-20", plan["bias_groups"])
        self.assertIn("ja_zh_lex:-8", plan["bias_groups"])
        self.assertIn("ja_chimera:-20", plan["bias_groups"])

    def test_registration_skips_empty_v2_groups(self):
        eng = srv.MockEngine(_ext_tokenizer(), bias_ctx=True)
        mgr = lg.LangGuardManager(_ext_tokenizer(), lg.LangGuardConfig.from_dict({"enabled": True, "mode": "ja"}))
        mgr.ensure_registered(eng)
        self.assertEqual(set(eng.bias_defs), {"ja_zh", "ja_ko", "ja_zh_func", "ja_other", "ja_fffd"})
        eng2 = srv.MockEngine(self.tok, bias_ctx=True)
        self._mgr().ensure_registered(eng2)
        self.assertTrue({"ja_zh_variant", "ja_zh_lex", "ja_chimera"} <= set(eng2.bias_defs))
        self.assertEqual(eng2.bias_ctx[1], "140-142,147")

    def test_kill_switch_restores_v1(self):
        env = {"ARCHI_LANG_GUARD_V2_LEX": "0"}
        self.assertTrue(lg.is_v2_lex_disabled(env))
        self.assertTrue(lg.is_v2_lex_disabled({"ARCH_LANG_GUARD_V2_LEX": "off"}))
        self.assertFalse(lg.is_v2_lex_disabled({}))
        cls = lg.classify_tokenizer(self.tok, v2_lex=False)
        self.assertEqual((cls.zh_variant_ids, cls.zh_lex_ids, cls.hangul_fragment_ids, cls.chimera_ids,
                          cls.space_en_func_ids), ([], [], [], [], []))
        self.assertEqual(cls.ctx_bias_ranges, cls.bare_lower_ascii_ranges)
        mgr = self._mgr()
        plan = mgr.resolve_request({}, _msgs("日本語で説明して"), False, env=env, engine_supports_ctx=True)
        self.assertEqual(plan["bias_groups"], "ja_zh_func")
        m = mgr.metrics(env=env)["lang_guard"]
        self.assertFalse(m["v2_lex_enabled"])
        ext = m["vocab_counts_ext"]
        self.assertEqual((ext["zh_variant"], ext["zh_lex"], ext["hangul_fragments"], ext["chimera"]), (0, 0, 0, 0))
        # re-enable reclassifies
        mgr.resolve_request({}, _msgs("日本語で説明して"), False, env={})
        self.assertGreater(mgr.metrics(env={})["lang_guard"]["vocab_counts_ext"]["zh_variant"], 0)

    def test_ctx_ranges_kill_switch_ext_tokenizer(self):
        cls = lg.classify_tokenizer(_ext_tokenizer(), v2_lex=False)
        self.assertEqual(cls.ctx_bias_ranges, "90-92,99")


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


class TestChatMLFallback(unittest.TestCase):
    MSGS = [{"role": "user", "content": "日本語で挨拶してください"}]

    def _fallback_tmpl(self, src):
        with redirect_stderr(io.StringIO()):
            t = _tmpl_from(src)
        t.template = None  # force built-in ChatML fallback regardless of jinja2 availability
        return t

    def test_no_template_unchanged(self):
        t = cc.ChatTemplateWrapper(None)
        self.assertFalse(t._fallback_qwen4)
        self.assertTrue(t.render(self.MSGS, None, True, False).endswith("<|im_start|>assistant\n"))
        self.assertTrue(t.render(self.MSGS, None, True, True).endswith("<|im_start|>assistant\n<think>\n"))

    def test_qwen38_fallback_unchanged(self):
        t = self._fallback_tmpl(QWEN38_LIKE)
        self.assertFalse(t._fallback_qwen4)
        out = t.render(self.MSGS, None, True, False)
        self.assertTrue(out.endswith("<|im_start|>assistant\n"))
        self.assertNotIn("<think></think>", out)
        self.assertNotIn("Reasoning effort", out)

    def test_qwen4_fallback_empty_think(self):
        t = self._fallback_tmpl(QWEN4_LIKE)
        self.assertTrue(t._fallback_qwen4)
        out_off = t.render(self.MSGS, None, True, False)
        self.assertTrue(out_off.endswith("<|im_start|>assistant\n<think></think>"))
        self.assertEqual(out_off, t.render(self.MSGS, None, True, None, reasoning_effort="off"))
        out_on = t.render(self.MSGS, None, True, True)
        self.assertTrue(out_on.endswith("<|im_start|>assistant\n<think>\n"))
        out_low = t.render(self.MSGS, None, True, None, reasoning_effort="low")
        self.assertTrue(out_low.endswith("<|im_start|>assistant\n<think>\n"))
        out_nogen = t.render(self.MSGS, None, False, False)
        self.assertNotIn("<think></think>", out_nogen)

    def test_qwen4_real_header_and_tools_fallback(self):
        src = (
            "{%- set effort = reasoning_effort | default('off') -%}\n"
            "{{- '<|im_start|>system\\nReasoning effort is set to ' + effort + '.<|im_end|>\\n' -}}\n"
            "{%- if effort == 'off' -%}{{- '</think>' -}}{%- endif -%}\n"
        )
        t = self._fallback_tmpl(src)
        self.assertTrue(t._fallback_qwen4)
        self.assertTrue(t._fallback_effort_header)
        out = t.render([{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}], None, True, False)
        self.assertEqual(out.count("<|im_start|>system\n"), 1)
        self.assertTrue(out.startswith("<|im_start|>system\nReasoning effort is set to off.\n\nsys<|im_end|>\n"))
        self.assertTrue(out.endswith("<|im_start|>assistant\n<think></think>"))
        tools = [{"type": "function", "function": {"name": "ping", "description": "d", "parameters": {"type": "object"}}}]
        out_t = t.render([{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}], tools, True, False)
        self.assertEqual(out_t.count("<|im_start|>system\n"), 1)
        self.assertTrue(out_t.startswith("<|im_start|>system\nReasoning effort is set to off.\n\nsys\n\n# Tools\n"))
        self.assertTrue(out_t.endswith("<|im_start|>assistant\n<think></think>"))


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
