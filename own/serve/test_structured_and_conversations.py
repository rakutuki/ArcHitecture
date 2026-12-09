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
        self.assertEqual(so.parse_response_format({"type": "json_object"}), {"type": "json_object"})

    def test_json_schema(self):
        r = so.parse_response_format({"type": "json_schema", "json_schema": {"name": "n", "schema": {"type": "object"}, "strict": 1}})
        self.assertEqual(r, {"type": "json_schema", "name": "n", "schema": {"type": "object"}, "strict": True})
        r = so.parse_response_format({"type": "json_schema", "json_schema": {"name": "n"}})
        self.assertIsNone(r["schema"])
        self.assertFalse(r["strict"])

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
        self.assertEqual(conv.list_conversations(None), {"enabled": False, "dir": None, "count": 0, "total_bytes": 0, "total_mib": 0.0, "items": []})
        d = conv.list_conversations(str(self.root))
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
        self.assertEqual(s, {"requests": 1, "valid_json": 1, "invalid_json": 0})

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
        self.assertEqual((c, d["enabled"], d["dir"], d["items"]), (200, False, None, []))
        self.assertEqual(_call(self.url + "/v1/conversations/a", method="DELETE")[0], 400)
        self.assertEqual(_call(self.url + "/metrics")[1]["conversations"], {"enabled": False, "count": 0, "total_mib": 0.0})


if __name__ == "__main__":
    unittest.main()
