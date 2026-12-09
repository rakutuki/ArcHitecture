# Origin: own (ArcHitecture)
# SPDX-License-Identifier: MIT
"""Tests: response_format (structured_output), /v1/conversations, /metrics additions."""
import json
import os
import shutil
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from own.serve import chat_codec as cc
from own.serve import conversations as conv
from own.serve import structured_output as so
from own.serve.server import MockEngine, MockVision, OwnServer, Service


class TestParse(unittest.TestCase):
    def test_noop(self):
        self.assertIsNone(so.parse_response_format(None))
        self.assertIsNone(so.parse_response_format({"type": "text"}))

    def test_json_object(self):
        self.assertEqual(so.parse_response_format({"type": "json_object"}), {"type": "json_object", "retry": None})

    def test_json_schema(self):
        r = so.parse_response_format({"type": "json_schema", "json_schema": {"name": "n", "schema": {"type": "object"}, "strict": 1}})
        self.assertEqual(r, {"type": "json_schema", "name": "n", "schema": {"type": "object"}, "strict": True, "retry": None})
        r = so.parse_response_format({"type": "json_schema", "json_schema": {"name": "n"}})
        self.assertIsNone(r["schema"])
        self.assertFalse(r["strict"])

    def test_retry_field(self):
        self.assertIs(so.parse_response_format({"type": "json_object", "retry": True})["retry"], True)
        r = so.parse_response_format({"type": "json_schema", "json_schema": {"name": "n", "retry": False, "strict": True}})
        self.assertIs(r["retry"], False)
        for bad in ({"type": "json_object", "retry": 1}, {"type": "json_object", "retry": "yes"},
                    {"type": "json_schema", "json_schema": {"name": "n", "retry": 0}}):
            with self.assertRaises(ValueError):
                so.parse_response_format(bad)

    def test_should_retry(self):
        f = so.should_retry_structured
        self.assertFalse(f(None))
        S = lambda **k: dict({"type": "json_schema", "name": "n", "schema": None, "strict": False, "retry": None}, **k)
        self.assertFalse(f(S()))
        self.assertTrue(f(S(strict=True)))
        self.assertTrue(f(S(retry=True)))
        self.assertFalse(f(S(strict=True, retry=False)))
        self.assertFalse(f({"type": "json_object", "retry": None}))
        self.assertTrue(f({"type": "json_object", "retry": True}))
        self.assertFalse(f({"type": "json_object", "retry": False}))

    def test_malformed(self):
        for bad in ("json", [], {"type": 3}, {"type": "xml"}, {}, {"type": "json_schema"},
                    {"type": "json_schema", "json_schema": {}},
                    {"type": "json_schema", "json_schema": {"name": ""}},
                    {"type": "json_schema", "json_schema": {"name": "n", "schema": []}},
                    {"type": "json_schema", "json_schema": {"name": "n", "schema": {"a": object()}}}):
            with self.assertRaises(ValueError, msg=repr(bad)):
                so.parse_response_format(bad)


class TestApply(unittest.TestCase):
    def test_appends_to_system_without_mutation(self):
        msgs = [{"role": "system", "content": "SYS"}, {"role": "user", "content": "hi"}]
        snap = json.dumps(msgs)
        out = so.apply_response_format_messages(msgs, {"type": "json_object"})
        self.assertEqual(json.dumps(msgs), snap)
        self.assertTrue(out[0]["content"].startswith("SYS\n\n"))
        self.assertIn("JSON object", out[0]["content"])
        self.assertIs(out[1], msgs[1])

    def test_prepends_system(self):
        msgs = [{"role": "user", "content": "hi"}]
        out = so.apply_response_format_messages(msgs, {"type": "json_object"})
        self.assertEqual((len(out), out[0]["role"]), (2, "system"))
        self.assertEqual(len(msgs), 1)

    def test_schema_in_contract(self):
        spec = so.parse_response_format({"type": "json_schema", "json_schema": {"name": "pt", "schema": {"type": "object", "title": "日本"}}})
        c = so.apply_response_format_messages([], spec)[0]["content"]
        self.assertIn("pt", c)
        self.assertIn('{"type": "object", "title": "日本"}', c)


class TestNormalize(unittest.TestCase):
    def test_plain(self):
        self.assertEqual(so.normalize_json_content('  {"a": 1}\n'), ('{"a": 1}', True))

    def test_fences(self):
        self.assertEqual(so.normalize_json_content('```json\n{"a": 1}\n```'), ('{"a": 1}', True))
        self.assertEqual(so.normalize_json_content('```\n[1, 2]\n```'), ('[1, 2]', True))

    def test_prose(self):
        self.assertEqual(so.normalize_json_content('Sure! {"a": {"b": [1]}} Done.'), ('{"a": {"b": [1]}}', True))
        self.assertEqual(so.normalize_json_content('Here: [1, 2] ok'), ('[1, 2]', True))

    def test_invalid(self):
        self.assertEqual(so.normalize_json_content("not json {oops"), ("not json {oops", False))
        self.assertEqual(so.normalize_json_content(""), ("", False))


class TestValidateSchema(unittest.TestCase):
    V = staticmethod(so.validate_json_schema)

    def test_empty(self):
        self.assertEqual(self.V(1, None), [])
        self.assertEqual(self.V(1, {}), [])

    def test_required_and_types(self):
        sc = {"type": "object", "required": ["a", "b"], "properties": {"a": {"type": "integer"}, "b": {"type": "string"}}}
        self.assertEqual(self.V({"a": 1, "b": "x"}, sc), [])
        e = self.V({"a": 1}, sc)
        self.assertEqual(len(e), 1)
        self.assertIn("'b'", e[0])
        self.assertTrue(self.V({"a": "1", "b": "x"}, sc))

    def test_integer_number_strictness(self):
        for bad in (True, 1.5, "1", None, [], {}):
            self.assertTrue(self.V(bad, {"type": "integer"}), repr(bad))
        self.assertEqual(self.V(3, {"type": "integer"}), [])
        for bad in (True, False, "1", None, [], {}):
            self.assertTrue(self.V(bad, {"type": "number"}), repr(bad))
        self.assertEqual(self.V(1.5, {"type": "number"}), [])
        self.assertEqual(self.V(2, {"type": "number"}), [])

    def test_other_types(self):
        self.assertEqual(self.V([1], {"type": "array"}), [])
        self.assertTrue(self.V({}, {"type": "array"}))
        self.assertEqual(self.V({}, {"type": "object"}), [])
        self.assertTrue(self.V([], {"type": "object"}))
        self.assertEqual(self.V(None, {"type": "null"}), [])
        self.assertTrue(self.V(0, {"type": "null"}))
        self.assertEqual(self.V(True, {"type": "boolean"}), [])
        self.assertTrue(self.V(1, {"type": "boolean"}))
        self.assertEqual(self.V(None, {"type": ["string", "null"]}), [])
        self.assertTrue(self.V(1, {"type": ["string", "null"]}))

    def test_enum_const_bool_vs_int(self):
        self.assertEqual(self.V(1, {"enum": [1, 2]}), [])
        self.assertTrue(self.V(True, {"enum": [1, 2]}))
        self.assertTrue(self.V(1, {"enum": [True]}))
        self.assertTrue(self.V(0, {"enum": [False]}))
        self.assertEqual(self.V(False, {"enum": [False]}), [])
        self.assertEqual(self.V("a", {"enum": ["a", "b"]}), [])
        self.assertTrue(self.V("c", {"enum": ["a", "b"]}))
        self.assertTrue(self.V(True, {"const": 1}))
        self.assertEqual(self.V(1.0, {"const": 1}), [])
        self.assertEqual(self.V({"k": [True]}, {"const": {"k": [True]}}), [])
        self.assertTrue(self.V({"k": [1]}, {"const": {"k": [True]}}))

    def test_additional_properties(self):
        sc = {"type": "object", "properties": {"a": {}}, "additionalProperties": False}
        self.assertEqual(self.V({"a": 1}, sc), [])
        self.assertTrue(self.V({"a": 1, "z": 2}, sc))
        self.assertEqual(self.V({"a": 1, "z": 2}, {"type": "object", "properties": {"a": {}}}), [])

    def test_nested(self):
        sc = {"type": "object", "required": ["items"], "properties": {"items": {"type": "array", "minItems": 1, "maxItems": 2,
              "items": {"type": "object", "required": ["id"], "properties": {"id": {"type": "integer", "minimum": 1, "maximum": 9},
                                                                              "tag": {"type": "string", "enum": ["x", "y"], "minLength": 1}}}}}}
        self.assertEqual(self.V({"items": [{"id": 1, "tag": "x"}]}, sc), [])
        e = self.V({"items": [{"id": 1}, {"tag": "q"}]}, sc)
        self.assertTrue(any("$.items[1]" in x and "'id'" in x for x in e))
        self.assertTrue(any("$.items[1].tag" in x for x in e))
        self.assertTrue(self.V({"items": []}, sc))
        self.assertTrue(self.V({"items": [{"id": 1}] * 3}, sc))
        self.assertTrue(self.V({"items": [{"id": 10}]}, sc))
        self.assertTrue(self.V({"items": [{"id": True}]}, sc))
        self.assertTrue(self.V({"items": [{"id": 1, "tag": ""}]}, sc))
        self.assertTrue(self.V({"items": [{"id": 1, "tag": "x"}]}, {"properties": {"items": {"items": {"properties": {"tag": {"maxLength": 0}}}}}}))

    def test_validate_structured_content(self):
        spec = {"type": "json_schema", "name": "n", "schema": {"type": "object", "required": ["a"]}}
        self.assertEqual(so.validate_structured_content('```json\n{"a": 1}\n```', spec), ('{"a": 1}', True, []))
        self.assertEqual(so.validate_structured_content("nope", spec), ("nope", False, ["output is not valid JSON"]))
        c, ok, errs = so.validate_structured_content("{}", spec)
        self.assertEqual((c, ok, len(errs)), ("{}", False, 1))
        self.assertEqual(so.validate_structured_content("[1]", {"type": "json_object"}), ("[1]", False, ["expected JSON object"]))

    def test_build_retry_messages(self):
        msgs = [{"role": "user", "content": "hi"}]
        out = so.build_retry_messages(msgs, "bad", ["e%d" % i for i in range(9)], {"type": "json_object"})
        self.assertEqual(len(msgs), 1)
        self.assertEqual([m["role"] for m in out], ["user", "assistant", "user"])
        self.assertEqual(out[1]["content"], "bad")
        self.assertIn("e4", out[2]["content"])
        self.assertNotIn("e5", out[2]["content"])
        self.assertEqual(so.build_retry_messages([], None, [], None)[0]["content"], "")


class TestConversationsUnit(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.root = Path(self.tmp) / "conv"

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_ids(self):
        for ok in ("a", "A.b-c_1", "x" * 128):
            self.assertTrue(conv.is_valid_session_id(ok))
        for bad in ("", ".", "..", "a/b", "a\\b", "a\x00b", "C:", "x" * 129, None, 5, "a b"):
            self.assertFalse(conv.is_valid_session_id(bad), repr(bad))

    def test_list_states(self):
        self.assertEqual(conv.list_conversations(None), {"enabled": False, "count": 0, "total_bytes": 0, "total_mib": 0.0, "items": []})
        d = conv.list_conversations(str(self.root))
        self.assertNotIn("dir", d)
        self.assertEqual(set(d), {"enabled", "count", "total_bytes", "total_mib", "items"})
        self.assertEqual((d["enabled"], d["count"], d["items"]), (True, 0, []))

    def test_list_and_delete(self):
        self.root.mkdir()
        (self.root / "s1").mkdir()
        (self.root / "s1" / "kv.bin").write_bytes(b"x" * 100)
        (self.root / "s2").mkdir()
        (self.root / "s2" / "kv.acz1").write_bytes(b"y" * 50)
        (self.root / "s3.bin").write_bytes(b"ACZ1" + b"z" * 10)
        os.utime(self.root / "s1", (1000, 1000))
        os.utime(self.root / "s1" / "kv.bin", (1000, 1000))
        d = conv.list_conversations(self.root)
        self.assertEqual(d["count"], 3)
        self.assertEqual(d["total_bytes"], 164)
        by = {i["id"]: i for i in d["items"]}
        self.assertEqual((by["s1"]["kind"], by["s1"]["files"], by["s1"]["bytes"], by["s1"]["compressed"]), ("dir", 1, 100, False))
        self.assertTrue(by["s2"]["compressed"])
        self.assertEqual((by["s3.bin"]["kind"], by["s3.bin"]["compressed"]), ("file", True))
        self.assertEqual(d["items"][-1]["id"], "s1")             # oldest last
        self.assertEqual(conv.summarize_conversations(self.root), {"enabled": True, "count": 3, "total_mib": d["total_mib"]})
        r = conv.delete_conversation(self.root, "s1")
        self.assertEqual((r["deleted"], r["freed_bytes"]), (True, 100))
        self.assertFalse((self.root / "s1").exists())
        self.assertTrue(conv.delete_conversation(self.root, "s3.bin")["deleted"])
        self.assertTrue(conv.delete_conversation(self.root, "nope")["not_found"])

    def test_delete_rejects_bad(self):
        self.root.mkdir()
        (Path(self.tmp) / "secret").write_text("x")
        for bad in ("../secret", "a/b", "..", ""):
            with self.assertRaises(ValueError):
                conv.delete_conversation(self.root, bad)
        with self.assertRaises(ValueError):
            conv.delete_conversation(None, "a")
        self.assertTrue((Path(self.tmp) / "secret").exists())


class _TextEngine(MockEngine):
    def __init__(self, tok, text):
        super().__init__(tok)
        self.text, self.seen = text, []

    def generate(self, ids, max_new, sampling, cancel_ev, embeddings=None):
        self.seen.append(list(ids))
        out = self.tok.encode(self.text)[:max_new]
        for t in out:
            yield t
        self.last = {"generated": len(out), "prompt_tokens": len(ids), "prompt_ms": 1, "decode_ms": 1, "finish": "stop",
                     "drafts_accepted": 0, "drafts_offered": 0, "reused": 0, "hits": 0, "lookups": 0}


def _call(url, payload=None, method=None, raw=False):
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(url, data=data, method=method, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            b = r.read()
            return r.status, (b.decode() if raw else json.loads(b))
    except urllib.error.HTTPError as e:
        b = e.read()
        e.close()
        return e.code, json.loads(b)


class Http(unittest.TestCase):
    text = '{"ok": true}'
    with_conv = True

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.cdir = str(Path(self.tmp) / "conv") if self.with_conv else None
        tok = cc.ByteTokenizer()
        self.eng = _TextEngine(tok, self.text)
        self.svc = Service(self.eng, tok, cc.ChatTemplateWrapper(None), "own-test", MockVision(), 0.0,
                           conversation_save_dir=self.cdir)
        self.srv = OwnServer(("127.0.0.1", 0), self.svc)
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        self.url = "http://127.0.0.1:%d" % self.srv.server_address[1]

    def tearDown(self):
        self.srv.shutdown()
        self.srv.server_close()
        self.svc.close()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def chat(self, **kw):
        p = {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 64}
        p.update(kw)
        return _call(self.url + "/v1/chat/completions", p)


class TestResponseFormat(Http):
    text = '```json\n{"ok": true}\n```'

    def test_json_object_unwraps_fence(self):
        c, r = self.chat(response_format={"type": "json_object"})
        self.assertEqual(c, 200)
        self.assertEqual(r["choices"][0]["message"]["content"], '{"ok": true}')
        s = _call(self.url + "/metrics")[1]["structured_outputs"]
        self.assertEqual(s, {"requests": 1, "valid_json": 1, "invalid_json": 0, "retries": 0, "schema_invalid": 0})

    def test_json_schema(self):
        rf = {"type": "json_schema", "json_schema": {"name": "x", "schema": {"type": "object"}}}
        c, r = self.chat(response_format=rf)
        self.assertEqual(r["choices"][0]["message"]["content"], '{"ok": true}')

    def test_bad_spec_400(self):
        for rf in ({"type": "bogus"}, "json", {"type": "json_schema", "json_schema": {"name": ""}}):
            self.assertEqual(self.chat(response_format=rf)[0], 400)

    def test_text_and_omitted_are_untouched(self):
        c0, r0 = self.chat()
        c1, r1 = self.chat(response_format={"type": "text"})
        self.assertEqual(r0["choices"][0]["message"]["content"], self.text)
        self.assertEqual(r1["choices"][0]["message"]["content"], self.text)
        self.assertEqual(self.eng.seen[0], self.eng.seen[1])
        self.assertEqual(_call(self.url + "/metrics")[1]["structured_outputs"]["requests"], 0)

    def test_contract_changes_prompt(self):
        self.chat()
        self.chat(response_format={"type": "json_object"})
        self.assertGreater(len(self.eng.seen[1]), len(self.eng.seen[0]))

    def test_stream_counts_request(self):
        data = urllib.request.Request(self.url + "/v1/chat/completions", method="POST",
                                      data=json.dumps({"messages": [{"role": "user", "content": "hi"}], "stream": True,
                                                       "response_format": {"type": "json_object"}}).encode(),
                                      headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(data, timeout=10) as r:
            body = r.read().decode()
        self.assertIn("[DONE]", body)
        s = _call(self.url + "/metrics")[1]["structured_outputs"]
        self.assertEqual((s["requests"], s["valid_json"], s["invalid_json"]), (1, 0, 0))


class TestResponseFormatProse(Http):
    text = 'Sure: {"a": [1, 2]} hope that helps'

    def test_prose_extracted(self):
        c, r = self.chat(response_format={"type": "json_object"})
        self.assertEqual(r["choices"][0]["message"]["content"], '{"a": [1, 2]}')


class TestResponseFormatInvalid(Http):
    text = "no json here"

    def test_fallback_keeps_output(self):
        c, r = self.chat(response_format={"type": "json_object"})
        self.assertEqual((c, r["choices"][0]["message"]["content"]), (200, "no json here"))
        s = _call(self.url + "/metrics")[1]["structured_outputs"]
        self.assertEqual((s["valid_json"], s["invalid_json"]), (0, 1))


class TestConversationEndpoints(Http):
    def test_list_delete_metrics(self):
        root = Path(self.cdir)
        self.assertEqual(_call(self.url + "/v1/conversations")[1]["count"], 0)
        root.mkdir()
        (root / "a").mkdir()
        (root / "a" / "k.acz1").write_bytes(b"1" * 10)
        (root / "b").mkdir()
        (root / "b" / "k.bin").write_bytes(b"2" * 10)
        c, d = _call(self.url + "/v1/conversations")
        self.assertEqual((c, d["enabled"], d["count"]), (200, True, 2))
        self.assertNotIn("dir", d)
        self.assertNotIn(self.tmp, json.dumps(d))
        self.assertEqual(_call(self.url + "/conversations")[1]["count"], 2)
        self.assertEqual({i["id"]: i["compressed"] for i in d["items"]}, {"a": True, "b": False})
        m = _call(self.url + "/metrics")[1]
        self.assertEqual((m["conversations"]["enabled"], m["conversations"]["count"]), (True, 2))
        self.assertGreaterEqual(m["uptime_s"], 0.0)
        self.assertIn("engine", m)
        c, r = _call(self.url + "/v1/conversations/a", method="DELETE")
        self.assertEqual((c, r["deleted"]), (200, True))
        self.assertFalse((root / "a").exists())
        self.assertEqual(_call(self.url + "/v1/conversations/a", method="DELETE")[0], 404)
        self.assertEqual(_call(self.url + "/conversations/b", method="DELETE")[0], 200)

    def test_traversal_400(self):
        Path(self.cdir).mkdir()
        (Path(self.tmp) / "secret").write_text("x")
        for p in ("/v1/conversations/..%2Fsecret", "/v1/conversations/a%2Fb", "/v1/conversations/..",
                  "/v1/conversations/", "/v1/conversations/%5C..%5Csecret"):
            self.assertEqual(_call(self.url + p, method="DELETE")[0], 400, p)
        self.assertTrue((Path(self.tmp) / "secret").exists())

    def test_other_delete_404(self):
        self.assertEqual(_call(self.url + "/v1/models/x", method="DELETE")[0], 404)


class TestConversationsDisabled(Http):
    with_conv = False

    def test_disabled(self):
        c, d = _call(self.url + "/v1/conversations")
        self.assertEqual((c, d["enabled"], d["items"], d["count"]), (200, False, [], 0))
        self.assertNotIn("dir", d)
        self.assertEqual(_call(self.url + "/v1/conversations/a", method="DELETE")[0], 400)
        self.assertEqual(_call(self.url + "/metrics")[1]["conversations"], {"enabled": False, "count": 0, "total_mib": 0.0})


class _SeqEngine(_TextEngine):
    """Returns texts[i] on the i-th generate() call (last repeats)."""

    def __init__(self, tok, texts):
        super().__init__(tok, texts[0])
        self.texts, self.n = texts, 0

    def generate(self, ids, max_new, sampling, cancel_ev, embeddings=None):
        self.text = self.texts[min(self.n, len(self.texts) - 1)]
        self.n += 1
        yield from super().generate(ids, max_new, sampling, cancel_ev, embeddings)


class _Srv(unittest.TestCase):
    texts = ['{"ok": true}']
    api_key = None

    def setUp(self):
        tok = cc.ByteTokenizer()
        self.eng = _SeqEngine(tok, self.texts)
        self.svc = Service(self.eng, tok, cc.ChatTemplateWrapper(None), "own-test", MockVision(), 0.0, api_key=self.api_key)
        self.srv = OwnServer(("127.0.0.1", 0), self.svc)
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        self.url = "http://127.0.0.1:%d" % self.srv.server_address[1]

    def tearDown(self):
        self.srv.shutdown()
        self.srv.server_close()
        self.svc.close()

    def chat(self, **kw):
        p = {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 64}
        p.update(kw)
        return _call(self.url + "/v1/chat/completions", p)

    def stats(self):
        return self.svc.structured_snapshot()


SCHEMA = {"type": "object", "required": ["n"], "properties": {"n": {"type": "integer"}}}


def _rf(**js):
    return {"type": "json_schema", "json_schema": dict({"name": "x", "schema": SCHEMA}, **js)}


class TestRetryDefaultOff(_Srv):
    texts = ['{"n": "bad"}', '{"n": 1}']

    def test_no_retry_by_default(self):
        c, r = self.chat(response_format=_rf())
        self.assertEqual((c, r["choices"][0]["message"]["content"]), (200, '{"n": "bad"}'))
        self.assertEqual(self.eng.n, 1)
        s = self.stats()
        self.assertEqual((s["requests"], s["retries"], s["valid_json"], s["invalid_json"], s["schema_invalid"]), (1, 0, 0, 1, 1))

    def test_strict_false_explicit(self):
        self.chat(response_format=_rf(strict=False))
        self.assertEqual((self.eng.n, self.stats()["retries"]), (1, 0))

    def test_strict_retry_false_suppressed(self):
        self.chat(response_format=_rf(strict=True, retry=False))
        self.assertEqual((self.eng.n, self.stats()["retries"]), (1, 0))


class TestRetryRecovers(_Srv):
    texts = ['{"n": "bad"}', '{"n": 1}']

    def test_strict_second_ok(self):
        c, r = self.chat(response_format=_rf(strict=True))
        self.assertEqual((c, r["choices"][0]["message"]["content"]), (200, '{"n": 1}'))
        self.assertEqual(self.eng.n, 2)
        s = self.stats()
        self.assertEqual((s["requests"], s["retries"], s["valid_json"], s["invalid_json"], s["schema_invalid"]), (1, 1, 1, 0, 0))
        self.assertGreater(len(self.eng.seen[1]), len(self.eng.seen[0]))        # corrective turns were appended

    def test_json_object_retry_true(self):
        self.eng.n = 0
        self.texts[:] = ["not json", '{"a": 1}']
        c, r = self.chat(response_format={"type": "json_object", "retry": True})
        self.assertEqual(r["choices"][0]["message"]["content"], '{"a": 1}')
        s = self.stats()
        self.assertEqual((self.eng.n, s["retries"], s["valid_json"], s["requests"]), (2, 1, 1, 1))
        self.texts[:] = ['{"n": "bad"}', '{"n": 1}']

    def test_json_object_default_no_retry(self):
        self.chat(response_format={"type": "json_object"})        # valid object; no retry anyway
        self.assertEqual(self.eng.n, 1)


class TestRetryMax1(_Srv):
    texts = ['{"n": "bad"}', '{"n": "still bad"}', '{"n": 1}']

    def test_stops_after_one(self):
        c, r = self.chat(response_format=_rf(strict=True))
        self.assertEqual((c, r["choices"][0]["message"]["content"]), (200, '{"n": "still bad"}'))
        self.assertEqual(self.eng.n, 2)
        s = self.stats()
        self.assertEqual((s["requests"], s["retries"], s["valid_json"], s["invalid_json"], s["schema_invalid"]), (1, 1, 0, 1, 1))


class TestNoRfNoOverhead(_Srv):
    texts = ["whatever"]

    def test_plain(self):
        c, r = self.chat()
        self.assertEqual(r["choices"][0]["message"]["content"], "whatever")
        self.assertEqual(self.stats(), {"requests": 0, "valid_json": 0, "invalid_json": 0, "retries": 0, "schema_invalid": 0})


class TestAuthOff(_Srv):
    def test_open(self):
        for p in ("/v1/models", "/metrics", "/v1/conversations", "/health"):
            self.assertEqual(_call(self.url + p)[0], 200, p)
        self.assertIs(_call(self.url + "/metrics")[1]["auth_enabled"], False)
        self.assertEqual(self.chat()[0], 200)


class TestAuthOn(_Srv):
    api_key = "s3cret-key"

    def req(self, path, payload=None, headers=None):
        data = json.dumps(payload).encode() if payload is not None else None
        rq = urllib.request.Request(self.url + path, data=data, headers=dict(headers or {}, **{"Content-Type": "application/json"}))
        try:
            with urllib.request.urlopen(rq, timeout=10) as r:
                return r.status, json.loads(r.read()), r.headers
        except urllib.error.HTTPError as e:
            b = e.read()
            e.close()
            return e.code, json.loads(b), e.headers

    ENDPOINTS = (("/v1/models", None), ("/metrics", None), ("/v1/conversations", None),
                 ("/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 8}),
                 ("/v1/tokenize", {"text": "abc"}))

    def test_health_exempt(self):
        for p in ("/health", "/api/health", "/health?x=1"):
            self.assertEqual(self.req(p)[0], 200, p)

    def test_rejects(self):
        for p, body in self.ENDPOINTS:
            for h in ({}, {"Authorization": "Bearer wrong"}, {"X-API-Key": "wrong"}, {"Authorization": "Basic s3cret-key"},
                      {"Authorization": "Bearer"}):
                c, d, hd = self.req(p, body, h)
                self.assertEqual(c, 401, (p, h))
                self.assertEqual(hd["WWW-Authenticate"], "Bearer")
                self.assertEqual(d, {"error": {"message": "Invalid or missing API key", "type": "authentication_error",
                                               "code": "invalid_api_key"}})
                self.assertNotIn("s3cret-key", json.dumps(d))
        self.assertEqual(self.eng.n, 0)

    def test_accepts(self):
        for p, body in self.ENDPOINTS:
            for h in ({"Authorization": "Bearer s3cret-key"}, {"Authorization": "  bEaReR   s3cret-key  "},
                      {"X-API-Key": "s3cret-key"}):
                self.assertEqual(self.req(p, body, h)[0], 200, (p, h))

    def test_metrics_flag_no_leak(self):
        c, d, _ = self.req("/metrics", None, {"X-API-Key": "s3cret-key"})
        self.assertIs(d["auth_enabled"], True)
        self.assertNotIn("s3cret-key", json.dumps(d))

    def test_delete_requires_auth(self):
        rq = urllib.request.Request(self.url + "/v1/conversations/a", method="DELETE")
        with self.assertRaises(urllib.error.HTTPError) as cm:
            urllib.request.urlopen(rq, timeout=10)
        self.assertEqual(cm.exception.code, 401)
        cm.exception.close()


class TestResolveApiKey(unittest.TestCase):
    def test_priority(self):
        from own.serve.server import resolve_api_key as r
        env = {"ARCHI_API_KEY": "e"}
        self.assertEqual(r("c", {"api_key": "j"}, env), "c")
        self.assertEqual(r(None, {"api_key": " j "}, env), "j")
        self.assertEqual(r("  ", {"api_key": ""}, env), "e")
        self.assertIsNone(r(None, {}, {}))
        self.assertIsNone(r(None, {}, {"ARCHI_API_KEY": "   "}))
        with self.assertRaises(ValueError):
            r(None, {"api_key": 5}, {})


class TestTokenize(_Srv):
    def test_text_prompt(self):
        for path in ("/v1/tokenize", "/tokenize"):
            for k in ("text", "prompt"):
                c, d = _call(self.url + path, {k: "abc"})
                self.assertEqual((c, d["count"], d["tokens"], d["model"]), (200, 3, [97, 98, 99], "own-test"))
                self.assertEqual(d["max_context"], 8192)
                self.assertNotIn("token_strings", d)

    def test_return_tokens_and_special(self):
        c, d = _call(self.url + "/v1/tokenize", {"text": "hé", "return_tokens": True})
        self.assertEqual(d["count"], len(d["tokens"]))
        self.assertEqual(len(d["token_strings"]), d["count"])
        self.assertEqual(d["token_strings"][0], "h")
        c, d = _call(self.url + "/v1/tokenize", {"text": "x", "add_special_tokens": False, "return_tokens": False})
        self.assertEqual(d["tokens"], [120])

    def test_messages(self):
        c, d = _call(self.url + "/v1/tokenize", {"messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(c, 200)
        want = self.svc.tok.encode(self.svc.tmpl.render([{"role": "user", "content": "hi"}], None, True, False))
        self.assertEqual(d["tokens"], want)
        c, d2 = _call(self.url + "/v1/tokenize", {"messages": [{"role": "user", "content": "hi"}], "add_generation_prompt": False})
        self.assertEqual(c, 200)
        self.assertLessEqual(d2["count"], d["count"])

    def test_bad_input_400(self):
        for body in ({}, {"text": "a", "prompt": "b"}, {"text": "a", "messages": []}, {"text": 5}, {"prompt": []},
                     {"messages": "x"}, {"messages": []}, {"messages": [1]}, {"text": "a", "return_tokens": "yes"},
                     {"text": "a", "add_special_tokens": 1}, {"text": None}):
            self.assertEqual(_call(self.url + "/v1/tokenize", body)[0], 400, body)
        rq = urllib.request.Request(self.url + "/v1/tokenize", data=b"{bad", method="POST")
        with self.assertRaises(urllib.error.HTTPError) as cm:
            urllib.request.urlopen(rq, timeout=10)
        self.assertEqual(cm.exception.code, 400)
        cm.exception.close()


if __name__ == "__main__":
    unittest.main()
