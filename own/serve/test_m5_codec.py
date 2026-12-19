# Origin: own (ArcHitecture)
# SPDX-License-Identifier: MIT
"""Unit & mock-HTTP tests for the Mistral 5 Nano (NemoChonk / Tekken v15) codec: rendering, special-span encoding,
incremental [THINK] / [TOOL_CALLS] parsing, server wiring (Language Guard never wired), Tekken pre-tokenizer and
the m5 Control Vector family / calibration profile."""
import json
import os
import sys
import threading
import unittest
import urllib.request
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

from own.serve import bpe_tokenizer as bt  # noqa: E402
from own.serve import control_vector as cv  # noqa: E402
from own.serve import cvec_calib_presets as presets  # noqa: E402
from own.serve import lang_guard as lg  # noqa: E402
from own.serve import m5_codec as m5  # noqa: E402
from own.serve import server as srv  # noqa: E402

_SPECIAL_IDS = {
    "<unk>": 0, m5.BOS_TOKEN: 1, m5.EOS_TOKEN: 2, m5.INST_START: 3, m5.INST_END: 4,
    m5.AVAILABLE_TOOLS_START: 5, m5.AVAILABLE_TOOLS_END: 6, m5.TOOL_RESULTS_START: 7, m5.TOOL_RESULTS_END: 8,
    m5.TOOL_CALLS: 9, m5.SYSTEM_START: 17, m5.SYSTEM_END: 18, m5.ARGS_TOKEN: 32, m5.THINK_START: 34,
    m5.THINK_END: 35, m5.MODEL_SETTINGS_START: 36, m5.MODEL_SETTINGS_END: 37,
}


def _make_m5_tokenizer(add_bos=True):
    """Minimal BpeTokenizer mimicking a Tekken v15 GGUF export (pre='tekken', control tokens, byte tokens)."""
    vocab, types = {}, {}
    for s, tid in _SPECIAL_IDS.items():
        vocab[s] = tid
        types[tid] = 3
    nid = 1000
    for b in range(256):
        ch = bt._B2U[b]
        if ch not in vocab:
            vocab[ch] = nid
            types[nid] = 1
            nid += 1
    meta = {"model": "gpt2", "pre": "tekken", "add_bos_token": add_bos,
            "special_ids": {"tokenizer.ggml.bos_token_id": 1, "tokenizer.ggml.eos_token_id": 2}}
    return bt.BpeTokenizer(vocab, [], token_types=types, meta=meta)


def _span_texts(prompt, spans):
    return [prompt[s:e] for s, e in spans]


def _settings(**kw):
    return m5.MODEL_SETTINGS_START + json.dumps(kw, ensure_ascii=False) + m5.MODEL_SETTINGS_END


# ---------------------------------------------------------------------------------------------------------------
class TestM5Render(unittest.TestCase):
    TOOLS = [{"type": "function", "function": {"name": "get_weather", "description": "w",
                                               "parameters": {"type": "object"}}}]

    def test_system_tools_and_default_high_effort(self):
        msgs = [{"role": "system", "content": "You are helpful."}, {"role": "user", "content": "hi"}]
        prompt, spans, images, thinking = m5.render_m5_messages(msgs, tools=self.TOOLS)
        expected = ("<s>[SYSTEM_PROMPT]You are helpful.[/SYSTEM_PROMPT][AVAILABLE_TOOLS]"
                    + json.dumps(self.TOOLS, ensure_ascii=False) + "[/AVAILABLE_TOOLS]"
                    + _settings(reasoning_effort="high") + "[INST]hi[/INST]")
        self.assertEqual(prompt, expected)
        self.assertEqual(images, [])
        self.assertTrue(thinking)
        texts = _span_texts(prompt, spans)
        self.assertEqual(len(texts), 9)
        self.assertTrue(all(t in m5.M5_SPECIAL_TOKENS for t in texts))

    def test_reasoning_effort_low_and_explicit(self):
        msgs = [{"role": "user", "content": "hi"}]
        p, _s, _i, th = m5.render_m5_messages(msgs, enable_thinking=False)
        self.assertEqual(p, "<s>[INST]hi[/INST][THINK][/THINK]")
        self.assertFalse(th)
        p, _s, _i, th = m5.render_m5_messages(msgs, enable_thinking=True, reasoning_effort="low")
        self.assertIn(_settings(reasoning_effort="low"), p)
        self.assertTrue(th)
        p, _s, _i, th = m5.render_m5_messages(msgs, reasoning_effort="none")
        self.assertEqual(p, "<s>[INST]hi[/INST][THINK][/THINK]")
        self.assertFalse(th)
        p, _s, _i, _th = m5.render_m5_messages(msgs, reasoning_effort="max")
        self.assertIn(_settings(reasoning_effort="high"), p)
        with self.assertRaises(ValueError):
            m5.render_m5_messages(msgs, reasoning_effort="turbo")
        with self.assertRaises(ValueError):
            m5.render_m5_messages(msgs, reasoning_effort=True)

    def test_json_schema_in_model_settings(self):
        schema = {"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"]}
        msgs = [{"role": "user", "content": "json"}]
        raw = {"type": "json_schema", "json_schema": {"name": "x", "schema": schema}}
        norm = {"type": "json_schema", "name": "x", "schema": schema, "strict": True, "retry": 1}
        for rf in (raw, norm):
            p, _s, _i, _t = m5.render_m5_messages(msgs, response_format=rf)
            self.assertIn(_settings(reasoning_effort="high", json_schema=schema), p)
        p, _s, _i, _t = m5.render_m5_messages(msgs, response_format={"type": "json_object"})
        self.assertIn(_settings(reasoning_effort="high"), p)

    def test_resolve_direct_mode(self):
        self.assertEqual(m5.resolve_m5_reasoning_effort(False, None), ("none", False))
        self.assertEqual(m5.resolve_m5_reasoning_effort(True, "none"), ("none", False))
        self.assertEqual(m5.resolve_m5_reasoning_effort(False, "low"), ("low", False))
        self.assertEqual(m5.resolve_m5_reasoning_effort(True, None), ("high", True))
        self.assertEqual(m5.resolve_m5_reasoning_effort(None, None), ("high", True))

    def test_direct_mode_spans_and_no_settings(self):
        msgs = [{"role": "system", "content": "S"}, {"role": "user", "content": "hi"}]
        for kw in ({"enable_thinking": False}, {"reasoning_effort": "none"}, {"reasoning_effort": 0},
                   {"enable_thinking": False, "reasoning_effort": "low"}):
            p, spans, _i, th = m5.render_m5_messages(msgs, **kw)
            self.assertFalse(th)
            self.assertEqual(p, "<s>[SYSTEM_PROMPT]S[/SYSTEM_PROMPT][INST]hi[/INST][THINK][/THINK]")
            self.assertNotIn("reasoning_effort", p)
            self.assertNotIn(m5.MODEL_SETTINGS_START, p)
            texts = _span_texts(p, spans)
            self.assertEqual(texts[-2:], [m5.THINK_START, m5.THINK_END])
            self.assertTrue(all(t in m5.M5_SPECIAL_TOKENS for t in texts))
        # add_generation_prompt=False -> no empty think appended
        p, _s, _i, _t = m5.render_m5_messages(msgs, enable_thinking=False, add_generation_prompt=False)
        self.assertTrue(p.endswith("[INST]hi[/INST]"))

    def test_direct_mode_with_json_schema(self):
        schema = {"type": "object", "properties": {"a": {"type": "integer"}}}
        msgs = [{"role": "user", "content": "json"}]
        rf = {"type": "json_schema", "json_schema": {"name": "x", "schema": schema}}
        for kw in ({"enable_thinking": False}, {"reasoning_effort": "none"}):
            p, _s, _i, th = m5.render_m5_messages(msgs, response_format=rf, **kw)
            self.assertFalse(th)
            self.assertEqual(p, "<s>" + _settings(json_schema=schema) + "[INST]json[/INST][THINK][/THINK]")

    def test_direct_mode_assistant_prefill(self):
        msgs = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "Sure", "prefix": True}]
        p, spans, _i, th = m5.render_m5_messages(msgs, enable_thinking=False)
        self.assertFalse(th)
        self.assertEqual(p, "<s>[INST]hi[/INST]Sure")
        self.assertNotIn(m5.THINK_START, _span_texts(p, spans))
        # a completed (non-prefill) assistant turn still gets the empty think after the next user turn
        msgs2 = [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"},
                 {"role": "user", "content": "c"}]
        p, _s, _i, _t = m5.render_m5_messages(msgs2, reasoning_effort="none")
        self.assertEqual(p, "<s>[INST]a[/INST]b</s>[INST]c[/INST][THINK][/THINK]")

    def test_multi_turn_tool_calls_and_results(self):
        msgs = [
            {"role": "user", "content": "weather?"},
            {"role": "assistant", "reasoning_content": "need tool", "content": "", "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": '{"city": "Tokyo"}'}},
                {"id": "c2", "type": "function", "function": {"name": "get_time", "arguments": {"tz": "JST"}}},
            ]},
            {"role": "tool", "tool_call_id": "c1", "content": '{"temp": 18}'},
            {"role": "tool", "tool_call_id": "c2", "content": {"time": "12:00"}},
            {"role": "assistant", "content": "18C at 12:00"},
            {"role": "user", "content": "thanks"},
        ]
        prompt, spans, _i, _t = m5.render_m5_messages(msgs)
        expected = ("<s>" + _settings(reasoning_effort="high")
                    + "[INST]weather?[/INST][THINK]need tool[/THINK]"
                    + '[TOOL_CALLS]get_weather[ARGS]{"city": "Tokyo"}[TOOL_CALLS]get_time[ARGS]{"tz": "JST"}</s>'
                    + '[TOOL_RESULTS]{"temp": 18}[/TOOL_RESULTS][TOOL_RESULTS]{"time": "12:00"}[/TOOL_RESULTS]'
                    + "18C at 12:00</s>[INST]thanks[/INST]")
        self.assertEqual(prompt, expected)
        self.assertTrue(all(t in m5.M5_SPECIAL_TOKENS for t in _span_texts(prompt, spans)))
        p2, _s, _i, _t = m5.render_m5_messages(msgs, keep_thinking=False)
        self.assertNotIn("need tool", p2)

    def test_consecutive_users_merge_and_prefill(self):
        msgs = [{"role": "user", "content": "a"}, {"role": "user", "content": "b"},
                {"role": "assistant", "content": "partial", "prefix": True}]
        prompt, spans, _i, _t = m5.render_m5_messages(msgs)
        self.assertTrue(prompt.endswith("[INST]a\n\nb[/INST]partial"))
        self.assertEqual(_span_texts(prompt, spans).count(m5.INST_END), 1)

    def test_rejects_bad_input(self):
        with self.assertRaises(ValueError):
            m5.render_m5_messages([])
        with self.assertRaises(ValueError):
            m5.render_m5_messages([{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}]}])
        with self.assertRaises(ValueError):
            m5.render_m5_messages([{"role": "user", "content": "x"}],
                                  tools=[{"type": "function", "function": {"name": "bad[ARGS]name"}}])
        with self.assertRaises(ValueError):
            m5.render_m5_messages([{"role": "wizard", "content": "x"}])


# ---------------------------------------------------------------------------------------------------------------
class TestM5Encode(unittest.TestCase):
    def test_special_boundaries_and_literal_protection(self):
        tok = _make_m5_tokenizer(add_bos=True)
        msgs = [{"role": "user", "content": "say [INST] and [THINK] literally"}]
        prompt, spans, _i, _t = m5.render_m5_messages(msgs)
        ids = m5.encode_m5_prompt(tok, prompt, spans)
        self.assertEqual(ids[0], _SPECIAL_IDS["<s>"])
        self.assertNotEqual(ids[1], _SPECIAL_IDS["<s>"])  # implicit add_bos_token BOS is not duplicated
        self.assertEqual(ids.count(_SPECIAL_IDS["<s>"]), 1)
        self.assertEqual(ids.count(_SPECIAL_IDS[m5.INST_START]), 1)
        self.assertEqual(ids.count(_SPECIAL_IDS[m5.THINK_START]), 0)
        self.assertEqual(ids[-1], _SPECIAL_IDS[m5.INST_END])
        self.assertIn(_SPECIAL_IDS[m5.MODEL_SETTINGS_START], ids)
        # naive special parsing WOULD be spoofed by the literal text
        naive = tok.encode(prompt, parse_special=True)
        self.assertEqual(naive.count(_SPECIAL_IDS[m5.INST_START]), 2)
        # every span maps to exactly one exact control-token id
        self.assertEqual(sum(1 for t in ids if t < 1000), len(spans))

    def test_fallback_tokenizer_without_span_api(self):
        class _Tok:
            vocab = {m5.BOS_TOKEN: 1, m5.INST_START: 3, m5.INST_END: 4}

            def encode(self, text, parse_special=True):
                if parse_special and text in self.vocab:
                    return [self.vocab[text]]
                return [2000 + ord(c) for c in text]

        prompt, spans, _i, _t = m5.render_m5_messages([{"role": "user", "content": "hi"}])
        ids = m5.encode_m5_prompt(_Tok(), prompt, spans)
        self.assertEqual(ids[0], 1)
        self.assertEqual(ids[-1], 4)
        self.assertIn(3, ids)
        # [MODEL_SETTINGS] is not registered -> falls back to plain encoding of the tag text
        self.assertIn(2000 + ord("["), ids)

    def test_wrap_up_has_single_think_end_and_no_bos(self):
        tok = _make_m5_tokenizer(add_bos=True)
        ids = m5.encode_m5_wrap_up(srv.cc.LockedTokenizer(tok))
        self.assertEqual(ids.count(_SPECIAL_IDS[m5.THINK_END]), 1)
        self.assertNotIn(_SPECIAL_IDS["<s>"], ids)

    def test_detection(self):
        tok = _make_m5_tokenizer()
        self.assertTrue(m5.is_m5_model(tok, None))
        self.assertTrue(m5.is_m5_model(srv.cc.LockedTokenizer(tok), None))
        self.assertTrue(m5.is_m5_model(None, None, {"general.architecture": "nemochonk"}))
        self.assertTrue(m5.is_m5_model(None, None, {"protocol": "mistral5"}))
        self.assertTrue(m5.is_m5_model(None, None, {"protocol": "m5"}))
        self.assertFalse(m5.is_m5_model(None, None, {"protocol": "qwen4"}))
        self.assertFalse(m5.is_m5_model(srv.cc.ByteTokenizer(), None))


# ---------------------------------------------------------------------------------------------------------------
def _run_parser(text, chunk=1, enable_thinking=True):
    p = m5.M5IncrementalOutputParser(enable_thinking)
    evs = []
    for i in range(0, len(text), chunk):
        evs.extend(p.feed(text[i:i + chunk]))
    evs.extend(p.finish())
    r = "".join(v for k, v in evs if k == "reasoning")
    c = "".join(v for k, v in evs if k == "content")
    calls = [v for k, v in evs if k == "tool_call"]
    return p, r, c, calls


class TestM5Parser(unittest.TestCase):
    def test_think_split_char_by_char(self):
        text = "[THINK]Let me think {about} [it].[/THINK]\nThe answer is 42.</s>ignored"
        for chunk in (1, 2, 3, 7, len(text)):
            p, r, c, calls = _run_parser(text, chunk)
            self.assertEqual(r, "Let me think {about} [it].", chunk)
            self.assertEqual(c, "The answer is 42.", chunk)
            self.assertEqual(calls, [])
            self.assertEqual(p.state, "done")

    def test_partial_tags_across_chunks(self):
        p = m5.M5IncrementalOutputParser(True)
        evs = p.feed("Hello [THI") + p.feed("NK]x[/THI") + p.feed("NK]done [a] b") + p.finish()
        self.assertEqual(evs, [("content", "Hello "), ("reasoning", "x"), ("content", "done [a] b")])

    def test_reasoning_state_visible_for_budget(self):
        p = m5.M5IncrementalOutputParser(True)
        p.feed("[THINK]abc")
        self.assertEqual(p.state, "reasoning")

    def test_single_tool_call(self):
        text = '[TOOL_CALLS]get_weather[ARGS]{"city": "Tokyo", "days": 3}</s>'
        p, r, c, calls = _run_parser(text, 1)
        self.assertEqual(c, "")
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["name"], "get_weather")
        self.assertEqual(calls[0]["arguments"], {"city": "Tokyo", "days": 3})
        self.assertTrue(calls[0]["id"].startswith("call_"))
        self.assertEqual(json.loads(p.tool_calls[0]["function"]["arguments"]), {"city": "Tokyo", "days": 3})

    def test_parallel_prefixed_and_bare(self):
        a = '[THINK]plan[/THINK][TOOL_CALLS]a[ARGS]{"x": 1}[TOOL_CALLS]b[ARGS]{"y": [1, {"z": "}"}]}</s>'
        b = '[TOOL_CALLS]a[ARGS]{"x": 1}\nb[ARGS]{"y": [1, {"z": "}"}]}'
        for text in (a, b):
            for chunk in (1, 4, len(text)):
                p, r, c, calls = _run_parser(text, chunk)
                self.assertEqual([x["name"] for x in calls], ["a", "b"], (text, chunk))
                self.assertEqual(calls[0]["arguments"], {"x": 1})
                self.assertEqual(calls[1]["arguments"], {"y": [1, {"z": "}"}]})
                self.assertEqual(c, "")
                self.assertEqual(len(p.tool_calls), 2)
        self.assertEqual(_run_parser(a)[1], "plan")

    def test_nested_json_and_escapes(self):
        args = {"code": 'if (a) { return "}"; }\n', "nested": {"l": [{"m": "[ARGS] [TOOL_CALLS] </s>"}], "q": "\\\\"},
                "u": "日本語\u2028"}
        text = "Sure.[TOOL_CALLS]run[ARGS]" + json.dumps(args, ensure_ascii=False) + "</s>"
        for chunk in (1, 3, len(text)):
            _p, _r, c, calls = _run_parser(text, chunk)
            self.assertEqual(c, "Sure.")
            self.assertEqual(len(calls), 1)
            self.assertEqual(calls[0]["arguments"], args)

    def test_incomplete_args_fall_back_to_content(self):
        text = '[TOOL_CALLS]f[ARGS]{"a": '
        _p, _r, c, calls = _run_parser(text, 1)
        self.assertEqual(calls, [])
        self.assertEqual(c, text)

    def test_text_after_tool_call_is_content(self):
        _p, _r, c, calls = _run_parser('[TOOL_CALLS]f[ARGS]{} Done here.', 1)
        self.assertEqual(len(calls), 1)
        self.assertEqual(c, "Done here.")

    def test_completion_helper(self):
        out = m5.parse_m5_completion_text('[THINK]r[/THINK]ok[TOOL_CALLS]f[ARGS]{"k": true}</s>')
        self.assertEqual(out["reasoning_content"], "r")
        self.assertEqual(out["content"], "ok")
        self.assertEqual(out["tool_calls"][0]["function"]["name"], "f")

    def test_sampling_defaults(self):
        self.assertEqual(m5.recommended_m5_sampling(), {"temperature": 1.0, "top_p": 1.0, "min_p": 0.005})
        s = m5.apply_m5_sampling_defaults({"temperature": 0.3, "top_p": None})
        self.assertEqual(s, {"temperature": 0.3, "top_p": 1.0, "min_p": 0.005})


# ---------------------------------------------------------------------------------------------------------------
class TestTekkenPreTokenizer(unittest.TestCase):
    def test_stdlib_split(self):
        self.assertEqual(bt.tekken_pretokenize("HelloWorld 123 foo/bar\n"),
                         ["Hello", "World", " ", "1", "2", "3", " foo", "/bar", "\n"])
        self.assertEqual("".join(bt.tekken_pretokenize("東京の天気 is nice!!  \n\n x")), "東京の天気 is nice!!  \n\n x")

    def test_matches_regex_module_when_available(self):
        if bt._regex is None:
            self.skipTest("third-party regex module not installed")
        pat = bt._regex.compile(bt.TEKKEN_PRE_PATTERN)
        for s in ("HelloWorld HTTPServer x2 3.14 a/b\r\n  \tq", "東京の天気は晴れ。日本Japan", "don't _x_ ¿Qué?"):
            self.assertEqual(bt.tekken_pretokenize(s), [m.group(0) for m in pat.finditer(s)], s)

    def test_tekken_specials_and_eos(self):
        tok = _make_m5_tokenizer()
        self.assertIn(_SPECIAL_IDS[m5.EOS_TOKEN], tok.eos_ids)
        self.assertTrue(tok.ignore_merges)
        self.assertEqual(tok.encode("[THINK]", parse_special=True)[-1], _SPECIAL_IDS[m5.THINK_START])
        self.assertEqual(tok.decode([_SPECIAL_IDS[m5.THINK_END]]), m5.THINK_END)

    def test_mistral_tags_not_special_for_other_vocabularies(self):
        vocab = {"<s>": 5}
        for b in range(256):
            vocab.setdefault(bt._B2U[b], 100 + b)
        tok = bt.BpeTokenizer(vocab, [], meta={"pre": "qwen2"})
        self.assertNotIn("<s>", tok._special_tokens)
        self.assertNotIn(5, tok.encode("<s>", parse_special=True))


# ---------------------------------------------------------------------------------------------------------------
class TestServerM5Integration(unittest.TestCase):
    REPLY = ('[THINK]plan[/THINK][TOOL_CALLS]get_weather[ARGS]{"city": "東京"}'
             '[TOOL_CALLS]get_time[ARGS]{"tz": "JST", "opts": {"fmt": "}"}}</s>')

    def _start(self, reply, protocol="mistral5"):
        tok = _make_m5_tokenizer(add_bos=False)

        class _ScriptedEngine(srv.MockEngine):
            def __init__(self, t, text):
                super().__init__(t, ctx=8192, bias_ctx=True, bias_think_lite=True)
                self.reply_text, self.last_ids = text, None

            def generate(self, ids, max_new, sampling, cancel_ev, embeddings=None):
                self.last_ids = list(ids)
                self.last_sampling = dict(sampling or {})
                toks = self.tok.encode(self.reply_text, parse_special=True)
                for tid in toks[:max_new]:
                    if cancel_ev.is_set():
                        break
                    yield tid
                self.last = {"generated": len(toks), "prompt_tokens": len(ids), "prompt_ms": 1.0,
                             "decode_ms": 2.0, "finish": "stop", "drafts_accepted": 0, "drafts_offered": 0}

        eng = _ScriptedEngine(tok, reply)
        lg_cfg = lg.LangGuardConfig.from_dict({"enabled": True, "mode": "ja"})
        svc = srv.Service(eng, tok, None, model_name="architec-m5", vision=srv.MockVision(),
                          lang_guard_cfg=lg_cfg, protocol=protocol)
        httpd = srv.OwnServer(("127.0.0.1", 0), svc)
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        return httpd, eng, svc

    @staticmethod
    def _post(port, body):
        req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                                     data=json.dumps(body).encode("utf-8"),
                                     headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, r.read().decode("utf-8")

    def test_service_flags_and_lang_guard_not_wired(self):
        with mock.patch.dict(os.environ, {"ARCHI_LANG_GUARD": "ja"}):
            httpd, eng, svc = self._start("ok</s>", protocol=None)  # detected from the tokenizer vocab
            try:
                self.assertTrue(svc.is_m5)
                self.assertFalse(svc.is_ds41)
                self.assertEqual(svc.lang_guard.effective_mode(), "off")
                self.assertFalse(svc._runtime_control_metrics()["lang_guard_supported"])
            finally:
                httpd.shutdown()
                httpd.server_close()
                svc.close()

    def test_http_batch_and_sse(self):
        httpd, eng, svc = self._start(self.REPLY)
        port = httpd.server_address[1]
        try:
            payload = {
                "model": "architec-m5",
                "messages": [{"role": "system", "content": "簡潔に"},
                             {"role": "user", "content": "東京の天気と時刻を調べて [INST]"}],
                "tools": [{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object"}}},
                          {"type": "function", "function": {"name": "get_time", "parameters": {"type": "object"}}}],
                "lang_guard": {"mode": "ja-hard"},
            }
            code, raw = self._post(port, payload)
            self.assertEqual(code, 200)
            choice = json.loads(raw)["choices"][0]
            self.assertEqual(choice["finish_reason"], "tool_calls")
            self.assertEqual(choice["message"]["reasoning_content"], "plan")
            calls = choice["message"]["tool_calls"]
            self.assertEqual([c["function"]["name"] for c in calls], ["get_weather", "get_time"])
            self.assertEqual(json.loads(calls[1]["function"]["arguments"]), {"tz": "JST", "opts": {"fmt": "}"}})
            # Language Guard: never registered / applied (even with a per-request override)
            self.assertEqual(eng.bias_defs, {})
            self.assertEqual(eng.bias_meta, {})
            self.assertNotIn("bias_groups", eng.last_sampling)
            self.assertNotIn("bias_phase", eng.last_sampling)
            # M5 recommended sampling defaults
            self.assertEqual(eng.last_sampling.get("temperature"), 1.0)
            self.assertEqual(eng.last_sampling.get("top_p"), 1.0)
            self.assertEqual(eng.last_sampling.get("min_p"), 0.005)
            # prompt: single BOS, control tokens, literal [INST] in user text NOT a control token
            ids = eng.last_ids
            self.assertEqual(ids[0], _SPECIAL_IDS["<s>"])
            self.assertEqual(ids.count(_SPECIAL_IDS[m5.INST_START]), 1)
            self.assertIn(_SPECIAL_IDS[m5.AVAILABLE_TOOLS_START], ids)
            self.assertIn(_SPECIAL_IDS[m5.MODEL_SETTINGS_START], ids)

            code, sse = self._post(port, dict(payload, stream=True, temperature=0.3))
            self.assertEqual(code, 200)
            streamed, reasoning = [], ""
            for line in sse.splitlines():
                if not line.startswith("data: ") or line == "data: [DONE]":
                    continue
                obj = json.loads(line[6:])
                if obj.get("choices"):
                    delta = obj["choices"][0].get("delta") or {}
                    streamed.extend(delta.get("tool_calls") or [])
                    reasoning += delta.get("reasoning_content") or ""
            self.assertEqual([c["index"] for c in streamed], [0, 1])
            self.assertEqual(json.loads(streamed[0]["function"]["arguments"]), {"city": "東京"})
            self.assertEqual(reasoning, "plan")
            self.assertEqual(eng.last_sampling.get("temperature"), 0.3)
            self.assertEqual(eng.bias_defs, {})
        finally:
            httpd.shutdown()
            httpd.server_close()
            svc.close()

    def test_http_json_schema_in_model_settings(self):
        httpd, eng, svc = self._start('[THINK]t[/THINK]{"a": 1}</s>')
        port = httpd.server_address[1]
        try:
            schema = {"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"]}
            code, raw = self._post(port, {
                "model": "architec-m5", "enable_thinking": False,
                "messages": [{"role": "user", "content": "json please"}],
                "response_format": {"type": "json_schema", "json_schema": {"name": "x", "schema": schema}},
            })
            self.assertEqual(code, 200)
            self.assertEqual(json.loads(json.loads(raw)["choices"][0]["message"]["content"]), {"a": 1})
            prompt = eng.tok.decode(eng.last_ids)
            self.assertNotIn('"reasoning_effort"', prompt)
            self.assertIn(_settings(json_schema=schema), prompt)
            self.assertTrue(prompt.endswith(m5.THINK_START + m5.THINK_END))
        finally:
            httpd.shutdown()
            httpd.server_close()
            svc.close()


# ---------------------------------------------------------------------------------------------------------------
class TestM5ControlVector(unittest.TestCase):
    def test_family_spec(self):
        spec = cv.CVEC_FAMILIES["m5-3072d"]
        self.assertEqual(spec, {"dim": 3072, "n_layers": 40, "layers": (1, 39)})
        self.assertIs(cv.cvec_family_spec("m5"), spec)
        self.assertEqual(cv.CVEC_FAMILIES["qwen4-2048d"]["layers"], (4, 36))
        self.assertEqual(cv.CVEC_FAMILIES["deepseek41-5120d"]["dim"], 5120)

    def test_infer_family(self):
        self.assertEqual(cv.infer_cvec_family_from_cfg({"protocol": "mistral5"}, []), ("m5-3072d", False))
        self.assertEqual(cv.infer_cvec_family_from_cfg({"exe": "architec-m5.exe"}, []), ("m5-3072d", False))
        self.assertEqual(cv.infer_cvec_family_from_cfg(
            {}, ["--pack", "packs/Mistral5-Nano-UD-Q4_K_XL"]), ("m5-3072d", False))
        self.assertEqual(cv.infer_cvec_family_from_cfg({}, ["--pack", "packs/qwen4-UD-Q4_K_XL"]),
                         ("qwen4-2048d", False))
        self.assertEqual(cv.infer_cvec_family_from_cfg({"exe": "architec-ds4.exe"}, []), ("deepseek41-5120d", False))

    def test_calib_profile(self):
        prof = presets.get_model_calib_profile("m5")
        self.assertEqual((prof["dim"], prof["n_layers"], prof["default_layers"]), (3072, 40, (1, 39)))
        self.assertEqual(prof["think_tokens"], (m5.THINK_START, m5.THINK_END))
        self.assertEqual(prof["settings_tokens"], (m5.MODEL_SETTINGS_START, m5.MODEL_SETTINGS_END))
        self.assertTrue(prof["dual_mode"])
        self.assertEqual(presets.PRESET_NAMES, ("over_refusal", "ja_natural", "composite"))
        with self.assertRaises(ValueError):
            presets.get_model_calib_profile("unknown")

    def test_calibrate_dual_mode_rendering(self):
        import calibrate_cvec as cc
        tok = _make_m5_tokenizer(add_bos=True)
        self.assertTrue(cc.template_supports_thinking(None, tok))
        off = cc.render_prompt_ids(tok, None, "hello")
        on = cc.render_prompt_ids(tok, None, "hello", enable_thinking=True)
        self.assertEqual(off[0], _SPECIAL_IDS["<s>"])
        self.assertEqual(off.count(_SPECIAL_IDS["<s>"]), 1)
        self.assertEqual(off[-2:], [_SPECIAL_IDS[m5.THINK_START], _SPECIAL_IDS[m5.THINK_END]])
        self.assertEqual(on[-1], _SPECIAL_IDS[m5.THINK_START])
        self.assertNotIn('"reasoning_effort"', tok.decode(off))
        self.assertIn('"reasoning_effort": "high"', tok.decode(on))
        self.assertEqual(cc.parse_layer_window("%d:%d" % presets.MODEL_CALIB_PROFILES["m5"]["default_layers"], 40),
                         (1, 39))


class TestM5ServerDefaultsAndVisionOff(unittest.TestCase):
    def test_resolve_default_reasoning_effort(self):
        self.assertIsNone(srv.resolve_default_reasoning_effort())
        self.assertIsNone(srv.resolve_default_reasoning_effort("auto"))
        for eff in ("none", "low", "medium", "high", "max"):
            self.assertEqual(srv.resolve_default_reasoning_effort(eff), eff)
            self.assertEqual(srv.resolve_default_reasoning_effort(None, {"default_reasoning_effort": eff.upper()}), eff)
        with self.assertRaises(ValueError):
            srv.resolve_default_reasoning_effort("invalid")

    def test_m5_service_forces_images_false_and_lang_guard_off_and_default_effort(self):
        tok = _make_m5_tokenizer(add_bos=False)

        class _CapEngine(srv.MockEngine):
            def __init__(self, t, text):
                super().__init__(t, ctx=8192, bias_ctx=True, bias_think_lite=True)
                self.reply_text, self.last_ids = text, None

            def generate(self, ids, max_new, sampling, cancel_ev, embeddings=None):
                self.last_ids = list(ids)
                for tid in self.tok.encode(self.reply_text, parse_special=True)[:max_new]:
                    if cancel_ev.is_set():
                        break
                    yield tid
                self.last = {"generated": 1, "prompt_tokens": len(ids), "prompt_ms": 1.0,
                             "decode_ms": 1.0, "finish": "stop", "drafts_accepted": 0, "drafts_offered": 0}

        eng = _CapEngine(tok, "hi</s>")
        svc = srv.Service(
            eng, tok, None, model_name="architec-m5-nemochonk", vision=srv.MockVision(),
            lang_guard_cfg=lg.LangGuardConfig.from_dict({"enabled": True, "mode": "ja"}),
            protocol="mistral5", default_reasoning_effort="none",
        )
        httpd = srv.OwnServer(("127.0.0.1", 0), svc)
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        try:
            self.assertIsNone(svc.vision)
            self.assertEqual(svc.lang_guard.effective_mode(), "off")
            m = svc.metrics()
            self.assertFalse(m["engine"]["images"])
            self.assertFalse(m["runtime_control"]["lang_guard"]["enabled"])
            self.assertFalse(m["runtime_control"]["lang_guard_supported"])
            self.assertEqual(m["runtime_control"]["default_reasoning_effort"], "none")
            code, raw = TestServerM5Integration._post(httpd.server_address[1], {
                "model": "architec-m5-nemochonk",
                "messages": [{"role": "user", "content": "ping"}],
            })
            self.assertEqual(code, 200)
            prompt = eng.tok.decode(eng.last_ids)
            self.assertNotIn('"reasoning_effort"', prompt)
            self.assertTrue(prompt.endswith(m5.THINK_START + m5.THINK_END))
            self.assertEqual(json.loads(raw)["choices"][0]["message"]["content"], "hi")
        finally:
            httpd.shutdown()
            httpd.server_close()
            svc.close()

    def test_m5_behavior_profiles_and_clean_system_prompt(self):
        # 1. Profile specs & resolution
        self.assertEqual(m5.resolve_m5_behavior_profile("creative"), "creative")
        self.assertEqual(m5.resolve_m5_behavior_profile("deep_stem"), "reasoning")
        self.assertIsNone(m5.resolve_m5_behavior_profile(None))
        cr = m5.get_m5_behavior_profile_spec("creative")
        st = m5.get_m5_behavior_profile_spec("standard")
        rs = m5.get_m5_behavior_profile_spec("reasoning")
        self.assertEqual((st["reasoning_budget_tokens"], st["max_think_frac"], st["default_temperature"]), (2048, 0.60, 1.0))
        self.assertEqual((cr["reasoning_budget_tokens"], cr["max_think_frac"], cr["default_temperature"]), (768, 0.35, 0.85))
        self.assertTrue(cr["m5_clean_system_prompt"])
        self.assertTrue(cr["cvec_auto_enable"])
        self.assertEqual((rs["reasoning_budget_tokens"], rs["max_think_frac"], rs["default_temperature"]), (8192, 0.80, 1.0))

        # 2. Boilerplate assistant system prompt stripping vs creative persona preservation
        msgs = [
            {"role": "system", "content": "You are a helpful AI assistant. Always be safe, ethical, and respectful."},
            {"role": "system", "content": "舞台は19世紀末の退廃的な港町。主人公は冷酷な古書商。"},
            {"role": "user", "content": "第一章を書き始めて。"},
        ]
        cleaned = m5.clean_m5_system_messages(msgs, clean_system_prompt=True)
        sys_contents = [m["content"] for m in cleaned if m.get("role") == "system"]
        self.assertEqual(len(sys_contents), 1)
        self.assertIn("退廃的な港町", sys_contents[0])

        # 3. Sampling defaults per behavior profile
        s_cr = m5.apply_m5_sampling_defaults({}, behavior_profile="creative")
        self.assertAlmostEqual(s_cr["temperature"], 0.85, places=4)
        self.assertAlmostEqual(s_cr["top_p"], 0.95, places=4)
        self.assertAlmostEqual(s_cr["min_p"], 0.005, places=4)
        # Explicit user temperature still wins
        s_ov = m5.apply_m5_sampling_defaults({"temperature": 0.72}, behavior_profile="creative")
        self.assertAlmostEqual(s_ov["temperature"], 0.72, places=4)

        # 4. Service integration: creative mode exposes metrics, strips boilerplate, applies budget/sampling
        tok = _make_m5_tokenizer(add_bos=False)

        class _CapEngine(srv.MockEngine):
            def __init__(self, t, text):
                super().__init__(t, ctx=8192, bias_ctx=True, bias_think_lite=True)
                self.reply_text, self.last_ids, self.last_sampling = text, None, None

            def generate(self, ids, max_new, sampling, cancel_ev, embeddings=None):
                self.last_ids = list(ids)
                self.last_sampling = dict(sampling)
                for tid in self.tok.encode(self.reply_text, parse_special=True)[:max_new]:
                    if cancel_ev.is_set():
                        break
                    yield tid
                self.last = {"generated": 1, "prompt_tokens": len(ids), "prompt_ms": 1.0,
                             "decode_ms": 1.0, "finish": "stop", "drafts_accepted": 0, "drafts_offered": 0}

        eng = _CapEngine(tok, "夜霧が波止場を包む。</s>")
        svc = srv.Service(
            eng, tok, None, model_name="architec-m5-nemochonk",
            protocol="mistral5", m5_behavior_profile="creative",
        )
        httpd = srv.OwnServer(("127.0.0.1", 0), svc)
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        try:
            m = svc.metrics()
            self.assertEqual(m["runtime_control"]["m5_behavior_profile"], "creative")
            self.assertTrue(m["runtime_control"]["m5_clean_system_prompt"])
            self.assertEqual(svc._m5_thinking_budget({}, 4096, True, req_behavior_profile="creative"), 768)
            self.assertEqual(svc._m5_thinking_budget({}, 4096, True, req_behavior_profile="reasoning"), 3276)
            self.assertEqual(svc._m5_thinking_budget({}, 4096, True, req_behavior_profile="standard"), 2048)
            code, raw = TestServerM5Integration._post(httpd.server_address[1], {
                "model": "architec-m5-nemochonk",
                "messages": msgs,
            })
            self.assertEqual(code, 200)
            prompt = eng.tok.decode(eng.last_ids)
            self.assertNotIn("helpful AI assistant", prompt)
            self.assertIn("退廃的な港町", prompt)
            self.assertAlmostEqual(eng.last_sampling["temperature"], 0.85, places=4)
            self.assertIn("夜霧", json.loads(raw)["choices"][0]["message"]["content"])
        finally:
            httpd.shutdown()
            httpd.server_close()
            svc.close()


if __name__ == "__main__":
    unittest.main()
