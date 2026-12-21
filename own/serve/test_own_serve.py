# Origin: own (ArcHitecture)
"""Unit/integration tests for own.serve (stdlib unittest; dummy child processes stand in for architec / architec-vision)."""
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from own.serve import chat_codec as cc
from own.serve.engine_ipc import ArchitecEngine, StrataEngine, sampling_keys
from own.serve.server import OwnServer, Service, conversation_save_args, learned_profile_args
from own.serve.vision_ipc import ResidentVision, VisionUnavailableError
from own.serve.winjob import (ENABLE_EXTENDED_FLAGS, ENABLE_QUICK_EDIT_MODE, ES_CONTINUOUS, ES_SYSTEM_REQUIRED,
                              KeepAwake, WinJob, disable_console_quick_edit)

ROOT = Path(__file__).resolve().parents[2]
TINY_PNG = ("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk"
            "+A8AAQUBAScY42YAAAAASUVORK5CYII=")

FAKE_ENGINE = r'''
import queue, sys, threading, time
q, stop = queue.Queue(), threading.Event()
def rd():
    for line in sys.stdin:
        if line.strip() == "STOP":
            stop.set()
        else:
            q.put(line)
    q.put(None)
threading.Thread(target=rd, daemon=True).start()
print("INFO engine=fake-1.0 expert_slots=7 spec_window=min-p", flush=True)
print("READY 4096 stop", flush=True)
while True:
    line = q.get()
    if line is None:
        break
    t = line.split()
    if not t:
        continue
    if t[0] == "QUIT":
        break
    open("cmds.log", "a").write(line)
    if t[0] not in ("GEN", "GENI"):
        continue
    stop.clear()
    ids = [int(i) for i in t[-1].split(",")]
    n = int(t[1])
    prompt = bytes(i for i in ids if i < 256).decode("utf-8", "replace")
    slow = "SLOWREQ" in prompt
    text = "OK"
    if "add_numbers" in prompt:
        text = '<tool_call>{"name":"add_numbers","arguments":{"a":2,"b":3}}</tool_call>'
    elif slow:
        text = "x" * 400
    elif "STOPTEST" in prompt:
        text = "hello STOP world"
    elif "JPTEST" in prompt:
        text = "日本語😀ok"
    elif "THINK_BUDGET" in prompt:
        if "I have thought about this long enough" in prompt:
            text = "final answer"
        else:
            text = "step1 step2 step3 step4 step5 step6 step7 </think> late"
    out = text.encode()[:n] if "add_numbers" not in prompt else text.encode()
    print("RESUME 0", flush=True)
    print("PP 0 %d 1 100" % len(ids), flush=True)
    print("PP %d %d 2 100" % (len(ids), len(ids)), flush=True)
    sent = 0
    for b in out:
        if stop.is_set():
            break
        print("T", b, flush=True)
        sent += 1
        if slow:
            time.sleep(0.02)
    print("DONE %d %d 5 10 stop 3 4 0" % (sent, len(ids)), flush=True)
'''

FAKE_VISION = r'''
import os, sys, time
open("vis_args.log", "w").write(" ".join(sys.argv[1:]) + "\n")
print("READY", flush=True)
for line in sys.stdin:
    t = line.split()
    if not t:
        continue
    if t[0] == "QUIT":
        break
    if t[0] == "ENC":
        data = open(t[1], "rb").read()
        open("enc.log", "a").write(t[1] + "\n")
        if os.path.exists("hang.flag"):
            os.remove("hang.flag")
            time.sleep(3600)
        if os.path.exists("slow.flag"):
            time.sleep(1.5)
        open(t[2], "wb").write(b"SVE" + data[:8])
        print("OK 4", flush=True)
    else:
        print("ERR bad command", flush=True)
'''


def http_json(url, payload=None, timeout=10):
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


class Rig:
    """Temp dir with fake engine/vision scripts."""

    def __init__(self):
        self.d = Path(tempfile.mkdtemp(prefix="ownserve-"))
        (self.d / "fake_engine.py").write_text(FAKE_ENGINE, encoding="utf-8")
        (self.d / "fake_vision.py").write_text(FAKE_VISION, encoding="utf-8")
        self.engine_cmd = [sys.executable, "-I", str(self.d / "fake_engine.py")]
        self.vision_cmd = [sys.executable, "-I", str(self.d / "fake_vision.py")]

    def engine(self, **kw):
        e = ArchitecEngine(self.engine_cmd, ["--max-context", "4096"], cwd=str(self.d), **kw)
        return e.wait_ready(20)

    def cmds(self):
        p = self.d / "cmds.log"
        return p.read_text().splitlines() if p.exists() else []

    def cleanup(self):
        shutil.rmtree(self.d, ignore_errors=True)


class TestWinJob(unittest.TestCase):
    def test_create_assign_close(self):
        job = WinJob()
        p = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
        try:
            ok = job.assign(p)
            self.assertIsInstance(ok, bool)
            job.close()
            job.close()                                   # idempotent
            if os.name == "nt" and ok:                    # KILL_ON_JOB_CLOSE
                p.wait(timeout=10)
                self.assertIsNotNone(p.poll())
        finally:
            if p.poll() is None:
                p.kill()
            p.wait()


class TestCodec(unittest.TestCase):
    def collect(self, text, step, thinking=False, tools=None):
        pr = cc.IncrementalOutputParser(thinking, tools)
        ev = []
        for i in range(0, len(text), step):
            ev += pr.feed(text[i:i + step])
        ev += pr.finish()
        r = "".join(t for k, t in ev if k == "reasoning")
        c = "".join(t for k, t in ev if k == "content")
        calls = [t for k, t in ev if k == "tool_call"]
        return r, c, calls

    def test_tool_xml(self):
        tools = [{"type": "function", "function": {"name": "calc", "parameters": {"properties": {"x": {"type": "integer"}}}}}]
        txt = "<tool_call><function=calc><parameter=x>42</parameter></function></tool_call>"
        for step in (1, 2, 3, 100):
            for dt in (tools, None):
                r, c, calls = self.collect(txt, step, tools=dt)
                self.assertEqual((r, c), ("", ""))
                self.assertEqual(len(calls), 1)
                self.assertEqual((calls[0]["name"], calls[0]["arguments"]), ("calc", {"x": 42}))
                self.assertTrue(calls[0]["id"].startswith("call_"))

    def test_tool_json_and_fence(self):
        body = '{"name":"calc","arguments":{"x":42}}'
        for txt in ("<tool_call>%s</tool_call>" % body, "<tool_call>\n```json\n%s\n```\n</tool_call>" % body):
            for step in (1, 3, 100):
                _, c, calls = self.collect(txt, step)
                self.assertEqual(c, "")
                self.assertEqual(calls[0]["arguments"], {"x": 42})

    def test_think_split(self):
        txt = "plan it</think>\n\nanswer<tool_call>{\"name\":\"f\",\"arguments\":{}}</tool_call>"
        for step in (1, 2, 3, 7, 100):
            r, c, calls = self.collect(txt, step, thinking=True)
            self.assertEqual((r, c), ("plan it", "answer"))
            self.assertEqual([x["name"] for x in calls], ["f"])
            self.assertNotIn("<", r + c)                  # no raw tag leaks

    def test_vision_expand_and_tokenizer(self):
        tok = cc.ByteTokenizer()
        self.assertEqual(tok.decode(tok.encode("héllo<think>x</think>")), "héllo<think>x</think>")
        lit = tok.encode("a" + cc.IMAGE_PAD + "b", parse_special=False)
        self.assertNotIn(tok.special_ids[cc.IMAGE_PAD], lit)
        ids = tok.encode("q" + cc.IMAGE_PLACEHOLDER + "z" + cc.IMAGE_PAD)
        out = cc.expand_image_tokens(ids, tok, [(None, 3)])
        pad = tok.special_ids[cc.IMAGE_PAD]
        self.assertEqual(out.count(pad), 3)               # literal pad was demoted to plain bytes
        self.assertEqual(tok.decode(out[-len(cc.IMAGE_PAD):]), cc.IMAGE_PAD)
        with self.assertRaises(ValueError):
            cc.expand_image_tokens(ids, tok, [(None, 3), (None, 3)])
        msgs, imgs = cc.extract_messages_and_images({"messages": [{"role": "user", "content": [
            {"type": "text", "text": "see"}, {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA"}}]}]})
        self.assertEqual(imgs, ["data:image/png;base64,AA"])
        self.assertIn(cc.IMAGE_PLACEHOLDER, msgs[0]["content"])

    def test_template_and_sampling(self):
        t = cc.ChatTemplateWrapper(None).render([{"role": "user", "content": "hi"}], None, True, True)
        self.assertTrue(t.endswith("assistant\n<think>\n"))
        # Regression: Qwen4 effort_header + leading system message merges into a single system block (with and without tools).
        msgs = [{"role": "system", "content": "You are helpful."}, {"role": "user", "content": "hi"}]
        out_no_tools = cc.ChatTemplateWrapper._chatml(msgs, None, True, False, empty_think="<think></think>", effort_header="off")
        self.assertEqual(out_no_tools.count(cc.IM_START + "system\n"), 1)
        self.assertTrue(out_no_tools.startswith(cc.IM_START + "system\nReasoning effort is set to off.\n\nYou are helpful." + cc.IM_END + "\n"))
        self.assertTrue(out_no_tools.endswith(cc.IM_START + "assistant\n<think></think>"))
        tools = [{"type": "function", "function": {"name": "ping", "description": "d", "parameters": {"type": "object"}}}]
        out_tools = cc.ChatTemplateWrapper._chatml(msgs, tools, True, False, empty_think="<think></think>", effort_header="off")
        self.assertEqual(out_tools.count(cc.IM_START + "system\n"), 1)
        self.assertTrue(out_tools.startswith(cc.IM_START + "system\nReasoning effort is set to off.\n\nYou are helpful.\n\n# Tools\n"))
        self.assertTrue(out_tools.endswith(cc.IM_START + "assistant\n<think></think>"))
        self.assertEqual(sampling_keys({"temperature": 0.7, "top_k": 0, "repetition_penalty": 1.1, "seed": 5,
                                        "architec_checkpoint": False}),
                         " temperature=0.7 top_k=64 penalty_repeat=1.1 penalty_last_n=64 seed=5 ckpt=0")
        self.assertEqual(sampling_keys({"temperature": 0, "top_p": 1}), "")

        class DummyTok:
            special_ids = {"tokenizer.ggml.eos_token_id": 248046}

            def encode(self, text, parse_special=False):
                return {"<|im_end|>": [248046], "<|endoftext|>": [248044]}.get(text, [1, 2])

            def decode(self, ids):
                return ""

        self.assertEqual(cc._LegacyTok(DummyTok()).eos_ids, [248044, 248046])


class TestIpc(unittest.TestCase):
    def setUp(self):
        self.rig = Rig()

    def tearDown(self):
        self.rig.cleanup()

    def test_engine_generate_and_stop(self):
        e = self.rig.engine(env={"OWN_SERVE_TEST_VAR": "42"})
        try:
            self.assertEqual((e.max_context, e.can_stop, e.info["version"], e.info["expert_slots"]), (4096, True, "fake-1.0", 7))
            ids = list(b"hello")
            toks = [t for t in e.generate(ids, 8, {"temperature": 0}, threading.Event()) if t is not None]
            self.assertEqual(bytes(toks), b"OK")
            self.assertEqual((e.last["generated"], e.last["finish"], e.last["drafts_accepted"], e.reused, e.progress), (2, "stop", 3, 0, 5))
            ev, got = threading.Event(), []
            for t in e.generate(list(b"SLOWREQ"), 400, {}, ev):
                if t is not None:
                    got.append(t)
                    if len(got) == 3:
                        ev.set()
            self.assertLess(len(got), 100)                # STOP honoured, then drained to DONE
            self.assertEqual(bytes(t for t in e.generate(ids, 8, {}, threading.Event()) if t is not None), b"OK")
            _ = [x for x in e.generate(ids, 8, {"temperature": 0.5}, threading.Event(), embeddings="C:\\tmp\\img.sve")]
            self.assertEqual(self.rig.cmds()[-1].split()[:4], ["GENI", "8", "temperature=0.5", "C:\\tmp\\img.sve"])
        finally:
            e.close()

    def test_build_service_appends_vision_flag(self):
        from own.serve.server import build_service
        cfg = {
            "exe": self.rig.engine_cmd,
            "args": ["--max-context", "4096"],
            "cwd": str(self.rig.d),
            "vision": {"exe": self.rig.vision_cmd, "mmproj": "mm.gguf", "model": "m.gguf", "gpu": False},
        }
        svc = build_service(cfg, engine_kind="architec")
        try:
            self.assertIn("--vision", svc.engine.cmd)
        finally:
            svc.close()

    def test_vision_cache(self):
        v = ResidentVision(self.rig.vision_cmd, "mm.gguf", "m.gguf", gpu=False, max_tokens=1024)
        try:
            args_text = (v.dir / "vis_args.log").read_text()
            self.assertNotIn("--gpu", args_text)
            self.assertIn("--max-tokens 1024", args_text)
            src = "data:image/png;base64," + TINY_PNG
            p1, n1 = v.encode(src)
            p2, n2 = v.encode(src)
            self.assertEqual((p1, n1), (p2, n2))
            self.assertTrue(p1.exists())
            self.assertEqual(len((v.dir / "enc.log").read_text().split()), 1)    # second call was a cache hit
            self.assertEqual(list(v.dir.glob("*.img")), [])
            with self.assertRaises(ValueError):
                v.encode("\\\\host\\share\\x.png")
            d = v.dir
        finally:
            v.shutdown()
        self.assertFalse(d.exists())


class ServerRig(unittest.TestCase):
    keepwarm = 0.0

    def setUp(self):
        self.rig = Rig()
        self.eng = self.rig.engine()
        self.vis = ResidentVision(self.rig.vision_cmd, "mm.gguf", "m.gguf")
        tok = cc.ByteTokenizer()
        self.svc = Service(self.eng, tok, cc.ChatTemplateWrapper(None), "own-test", self.vis, self.keepwarm)
        self.srv = OwnServer(("127.0.0.1", 0), self.svc)
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        self.url = "http://127.0.0.1:%d" % self.srv.server_address[1]

    def tearDown(self):
        self.srv.shutdown()
        self.srv.server_close()
        self.svc.close()
        self.rig.cleanup()


class TestServer(ServerRig):
    def test_smoke_5_of_5(self):
        spec = importlib.util.spec_from_file_location("smoke_api_vision", ROOT / "own" / "harness" / "smoke_api_vision.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        res = mod.run_smoke(self.url, model="own-test", timeout=15)
        self.assertEqual([s["step"] for s in res["steps"]],
                         ["health_metrics", "chat_stream", "tool_calling", "vision_input", "post_metrics_health"])
        self.assertTrue(res["ok"], json.dumps(res, indent=1))
        tool = res["steps"][2]["detail"]
        self.assertEqual((tool["tool_calls_count"], tool["finish_reason"]), (1, "tool_calls"))
        self.assertTrue(any(c.startswith("GENI") for c in self.rig.cmds()))

    def test_metrics_schema(self):
        http_json(self.url + "/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 4})
        m = http_json(self.url + "/metrics")
        self.assertEqual((m["engine"]["version"], m["engine"]["expert_slots"], m["engine"]["spec_window"]),
                         ("fake-1.0", 7, "min-p"))
        self.assertEqual((m["engine"]["model"], m["engine"]["max_context"], m["engine"]["images"]), ("own-test", 4096, True))
        self.assertIsNone(m["engine_failure"])
        self.assertIn("since", m["totals"])
        self.assertEqual(m["totals"]["requests"], 1)
        for k in ("state", "queued", "prompt_read", "prompt_total", "generated", "tok_s", "prefill_tok_s_mean"):
            self.assertIn(k, m["live"])
        r = m["requests"][0]
        for k in ("time", "duration_s", "finish", "prompt_tokens", "reused", "output_tokens", "prompt_total", "prompt_read",
                  "engine_generated", "prompt_ms", "decode_ms", "decode_tok_s", "hit_rate", "drafts_offered",
                  "drafts_accepted", "wallclock_s"):
            self.assertIn(k, r)
        self.assertEqual((r["output_tokens"], r["drafts_offered"], r["drafts_accepted"]), (2, 4, 3))
        self.assertEqual(http_json(self.url + "/health"), {"loaded": True, "status": "ok"})
        self.assertEqual(http_json(self.url + "/v1/models")["data"][0]["id"], "own-test")
        self.assertGreaterEqual(m["uptime_s"], 0.0)
        self.assertEqual(m["conversations"], {"enabled": False, "count": 0, "total_mib": 0.0})
        self.assertEqual(m["structured_outputs"], {"requests": 0, "valid_json": 0, "invalid_json": 0, "retries": 0, "schema_invalid": 0})

    def test_bad_request_is_400(self):
        try:
            http_json(self.url + "/v1/chat/completions", {"messages": []})
            self.fail("expected 400")
        except urllib.error.HTTPError as e:
            self.assertEqual(e.code, 400)
            e.close()


class TestModelAliases(ServerRig):
    def setUp(self):
        super().setUp()
        self.svc.model_name = "architec-ud-iq4-xs"

    def _status(self, path):
        try:
            return 200, http_json(self.url + path)
        except urllib.error.HTTPError as e:
            e.close()
            return e.code, None

    def test_models_list_canonical_only(self):
        for p in ("/v1/models", "/models"):
            d = http_json(self.url + p)
            self.assertEqual(d["data"], [{"id": "architec-ud-iq4-xs", "object": "model", "owned_by": "architecture"}])
            self.assertNotIn("xe-strata", json.dumps(d))

    def test_model_by_id_accepts_canonical_and_legacy(self):
        card = {"id": "architec-ud-iq4-xs", "object": "model", "owned_by": "architecture"}
        for p in ("/v1/models/architec-ud-iq4-xs", "/models/architec-ud-iq4-xs",
                  "/v1/models/xe-strata-ud-iq4-xs", "/models/xe-strata-ud-iq4-xs"):
            self.assertEqual(self._status(p), (200, card), p)
        self.assertEqual(self._status("/v1/models/unknown-model")[0], 404)
        self.assertEqual(self._status("/v1/models/xe-strata-iq3-s")[0], 404)

    def test_chat_with_legacy_model_returns_canonical(self):
        for m in ("xe-strata-ud-iq4-xs", "architec-ud-iq4-xs", None):
            body = {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 2, "temperature": 0}
            if m:
                body["model"] = m
            r = http_json(self.url + "/v1/chat/completions", body)
            self.assertEqual(r["model"], "architec-ud-iq4-xs")

    def test_alias_helpers(self):
        from own.serve.server import canonical_model_aliases, matches_model_id
        self.assertEqual(canonical_model_aliases("architec-iq3-s"), ["xe-strata-iq3-s"])
        self.assertEqual(canonical_model_aliases("xe-strata-iq3-s"), ["architec-iq3-s"])
        self.assertEqual(canonical_model_aliases("default"), [])
        self.assertTrue(matches_model_id("xe-strata-iq3-s", "architec-iq3-s"))
        self.assertFalse(matches_model_id("xe-strata-gyro-m", "architec-iq3-s"))


class TestKeepwarm(ServerRig):
    keepwarm = 0.2

    def test_keepwarm_probes_when_idle(self):
        end = time.time() + 8
        while time.time() < end and self.svc.metrics()["keepwarm"]["count"] < 2:
            time.sleep(0.1)
        m = self.svc.metrics()
        self.assertGreaterEqual(m["keepwarm"]["count"], 2)       # keepwarm probes are counted in their own section
        self.assertTrue(any(c.startswith("GEN 1 ") and "ckpt=0" in c for c in self.rig.cmds()))
        self.assertEqual((m["requests"], m["totals"]["requests"]), ([], 0))     # ... and never in history/totals
        self.assertEqual((m["keepwarm"]["failures"], m["latency_summary"]["samples"]), (0, 0))
        self.assertIsNotNone(m["keepwarm"]["last_ok_ts"])


class TestProdHooks(unittest.TestCase):
    def test_conversation_save_and_learned_profile_args(self):
        import struct
        with tempfile.TemporaryDirectory(prefix="ownhooks-") as td:
            d = Path(td)
            base_p = d / "base.bin"
            learned_p = d / "learned.bin"
            mismatch_p = d / "mismatch.bin"
            base_p.write_bytes(b"STRP" + struct.pack("<5I", 1, 48, 512, 100, 1) + struct.pack("<2H", 0, 0) + b"\x00" * 16)
            learned_p.write_bytes(b"STRP" + struct.pack("<5I", 1, 48, 512, 100, 1) + struct.pack("<2H", 1, 2) + b"\x00" * 16)
            mismatch_p.write_bytes(b"STRP" + struct.pack("<5I", 1, 32, 512, 100, 1) + struct.pack("<2H", 0, 0) + b"\x00" * 16)

            cfg = {
                "cwd": str(d),
                "conversation_save": "conv",
                "conversation_save_compress": True,
                "conversation_save_mib": 2048,
                "expert_profile_save": "learned.bin",
                "expert_profile_save_every": 15,
            }
            args = ["--expert-profile", "base.bin"]
            args = conversation_save_args(cfg, args)
            args = learned_profile_args(cfg, args)
            self.assertIn("--conversation-save", args)
            self.assertIn("--conversation-save-compress", args)
            self.assertIn("--conversation-save-mib", args)
            self.assertIn("--expert-profile-save", args)
            self.assertIn("--expert-profile-save-every", args)
            self.assertEqual(args[args.index("--expert-profile") + 1], "learned.bin")

            cfg2 = {"cwd": str(d), "expert_profile_save": "mismatch.bin"}
            args2 = learned_profile_args(cfg2, ["--expert-profile", "base.bin"])
            self.assertEqual(args2[args2.index("--expert-profile") + 1], "base.bin")

            with self.assertRaises(ValueError):
                conversation_save_args({"conversation_save": "c", "conversation_save_compress": "yes"}, [])

    def test_keepawake_and_reasoning_budget(self):
        states = []
        ev = threading.Event()

        def rec(flag):
            states.append(flag)
            ev.set()

        ka = KeepAwake(rec)
        rig = Rig()
        eng = rig.engine()
        tok = cc.ByteTokenizer()
        svc = Service(eng, tok, cc.ChatTemplateWrapper(None), "own-hooks", None, 0.0, 4096,
                      reasoning_budget_tokens=6, keep_awake=ka)
        srv = OwnServer(("127.0.0.1", 0), svc)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        url = "http://127.0.0.1:%d" % srv.server_address[1]
        try:
            r = http_json(url + "/v1/chat/completions", {
                "messages": [{"role": "user", "content": "THINK_BUDGET"}],
                "max_tokens": 128,
                "chat_template_kwargs": {"enable_thinking": True},
            })
            msg = r["choices"][0]["message"]
            self.assertEqual(msg["content"], "final answer")
            self.assertIn("step1", msg["reasoning_content"])
            self.assertTrue(ev.wait(timeout=3))
            deadline = time.time() + 3
            while len(states) < 2 and time.time() < deadline:
                time.sleep(0.02)
            self.assertIn(ES_CONTINUOUS | ES_SYSTEM_REQUIRED, states)
            self.assertEqual(states[-1], ES_CONTINUOUS)
            try:
                http_json(url + "/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}],
                                                          "reasoning_budget_tokens": "bad"})
                self.fail("expected 400")
            except urllib.error.HTTPError as e:
                self.assertEqual(e.code, 400)
                e.close()
        finally:
            srv.shutdown()
            srv.server_close()
            svc.close()
            rig.cleanup()


class TestAsyncVision(unittest.TestCase):
    def setUp(self):
        self.rig = Rig()
        self.src = "data:image/png;base64," + TINY_PNG

    def tearDown(self):
        self.rig.cleanup()

    def test_deferred_start_then_encode(self):
        ev = threading.Event()
        t0 = time.time()
        v = ResidentVision(self.rig.vision_cmd, "mm.gguf", "m.gguf", async_ready=True, defer_until=ev)
        try:
            self.assertLess(time.time() - t0, 1.0)
            time.sleep(0.4)
            self.assertIsNone(v.proc)
            self.assertFalse((v.dir / "vis_args.log").exists())
            ev.set()
            v.ensure_ready(20)
            self.assertTrue(v.alive())
            p, n = v.encode(self.src)
            self.assertEqual(n, 4)
            self.assertTrue(p.exists())
        finally:
            v.shutdown()

    def test_early_encode_kicks_launch(self):
        v = ResidentVision(self.rig.vision_cmd, "mm.gguf", "m.gguf", async_ready=True, defer_until=threading.Event())
        try:
            self.assertIsNone(v.proc)
            p, n = v.encode(self.src)                    # defer_until never set: encode must kick it
            self.assertEqual(n, 4)
            self.assertTrue(v._started)
        finally:
            v.shutdown()

    def test_shutdown_before_defer_never_launches(self):
        v = ResidentVision(self.rig.vision_cmd, "mm.gguf", "m.gguf", async_ready=True, defer_until=threading.Event())
        d = v.dir
        v.shutdown()
        self.assertIsNone(v.proc)
        self.assertFalse(v._started)
        self.assertFalse(v._bg_thread.is_alive())
        self.assertFalse(v.alive())
        self.assertFalse(d.exists())
        with self.assertRaises(VisionUnavailableError):
            v.ensure_ready(1)

    def test_failed_start_is_503_bad_image_is_400(self):
        bad = [sys.executable, "-I", "-c", "import sys; sys.exit(3)"]
        v = ResidentVision(bad, "mm.gguf", "m.gguf", async_ready=True, ready_timeout_s=10)
        eng = self.rig.engine()
        svc = Service(eng, cc.ByteTokenizer(), cc.ChatTemplateWrapper(None), "own-test", v, 0.0)
        srv = OwnServer(("127.0.0.1", 0), svc)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        url = "http://127.0.0.1:%d/v1/chat/completions" % srv.server_address[1]
        try:
            def post(img):
                body = {"messages": [{"role": "user", "content": [
                    {"type": "text", "text": "see"}, {"type": "image_url", "image_url": {"url": img}}]}], "max_tokens": 4}
                try:
                    http_json(url, body)
                except urllib.error.HTTPError as e:
                    e.close()
                    return e.code
                return 200
            self.assertEqual(post(self.src), 503)
            self.assertEqual(post("//host/share/x.png"), 400)
        finally:
            srv.shutdown()
            srv.server_close()
            svc.close()


def sse(url, payload, timeout=15):
    """POST a streaming request; returns (parsed data chunks, saw_done)."""
    req = urllib.request.Request(url, data=json.dumps(dict(payload, stream=True)).encode(),
                                 headers={"Content-Type": "application/json"})
    chunks, done = [], False
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for raw in r:
            line = raw.decode("utf-8").strip()
            if line == "data: [DONE]":
                done = True
            elif line.startswith("data: "):
                chunks.append(json.loads(line[6:]))
    return chunks, done


def sse_text(chunks):
    return "".join(c["choices"][0]["delta"].get("content", "") for c in chunks if c.get("choices"))


class CountingTok:
    """ByteTokenizer wrapper counting the characters sent to encode()."""
    is_fallback = True

    def __init__(self):
        self.t, self.chars, self.calls = cc.ByteTokenizer(), 0, 0
        self.eos_ids = self.t.eos_ids

    def encode(self, text, parse_special=True):
        self.chars += len(text)
        self.calls += 1
        return self.t.encode(text, parse_special=parse_special)

    def decode(self, ids):
        return self.t.decode(ids)


class SpmLikeTok:
    """Context-dependent detokenizer: the first token of a decode() call loses one leading space (SentencePiece style)."""

    def __init__(self, pieces):
        self.pieces = pieces

    def decode(self, ids):
        s = "".join(self.pieces[i] for i in ids)
        return s[1:] if s.startswith(" ") else s


class TestIncrementalDecoder(unittest.TestCase):
    def run_dec(self, tok, ids):
        d, parts = cc.IncrementalTokenDecoder(tok), []
        for t in ids:
            parts.append(d.push(t))
        parts.append(d.flush())
        return "".join(parts), parts

    def test_exact_vs_full_decode(self):
        tok = cc.ByteTokenizer()
        cases = ["plain ascii text, with  spaces\n", "日本語のテキスト、マルチバイトが分割される", "emoji 😀🎉 and 👨‍👩‍👧 mix é",
                 "<think>考える</think>答え<tool_call>{\"name\":\"f\",\"arguments\":{\"x\":\"日本\"}}</tool_call>",
                 "<|im_start|>assistant\nhi<|im_end|>\n"]
        for text in cases:
            ids = tok.encode(text)
            got, parts = self.run_dec(tok, ids)
            self.assertEqual(got, tok.decode(ids), text)
            self.assertNotIn(chr(0xFFFD), "".join(parts))
        # multi-byte chars are held back until complete: "日" = 3 byte tokens -> "", "", "日"
        _, parts = self.run_dec(tok, tok.encode("日"))
        self.assertEqual(parts[:3], ["", "", "日"])

    def test_leading_space_context(self):
        tok = SpmLikeTok({0: "Hello", 1: " world", 2: " again"})
        got, _ = self.run_dec(tok, [0, 1, 2])
        self.assertEqual(got, "Hello world again")                 # naive per-token decode would give "Helloworldagain"

    def test_forced_flush_on_broken_bytes(self):
        tok = cc.ByteTokenizer()
        d = cc.IncrementalTokenDecoder(tok)
        outs = [d.push(0xE6) for _ in range(12)]                    # lone lead bytes never resolve
        self.assertTrue(any(outs))                                   # force-flushed after MAX_PENDING
        self.assertEqual(sum(len(o) for o in outs) + len(d.flush()), len(tok.decode([0xE6] * 12)))


class TestPromptCache(unittest.TestCase):
    def convo(self, n, tools=None):
        msgs = [{"role": "system", "content": "sys"}]
        for i in range(n):
            msgs += [{"role": "user", "content": "質問 %d " % i + "q" * 50}, {"role": "assistant", "content": "answer %d" % i}]
        msgs.append({"role": "user", "content": "next"})
        return cc.ChatTemplateWrapper(None).render(msgs, tools, True, None)

    def test_turn_boundary_reuse_is_exact(self):
        tok = CountingTok()
        pc = cc.PromptTokenCache(tok, verify=False)
        ref = cc.ByteTokenizer()
        p1, p2, p3 = self.convo(3), self.convo(4), self.convo(6)
        ids1, hit1 = pc.encode(p1)
        self.assertFalse(hit1)
        self.assertEqual(ids1, ref.encode(p1))
        before = tok.chars
        ids2, hit2 = pc.encode(p2)
        self.assertTrue(hit2)
        self.assertEqual(ids2, ref.encode(p2))
        self.assertLess(tok.chars - before, len(p2) // 2)           # only the tail was tokenized
        ids3, hit3 = pc.encode(p3)
        self.assertEqual((ids3, hit3), (ref.encode(p3), True))
        self.assertEqual(pc.encode(p3), (ref.encode(p3), True))     # exact hit
        self.assertEqual(pc.verify_fail, 0)
        self.assertEqual(pc.stats()["prefix_hits"], 2)

    def test_divergence_inside_turn_and_literal_specials(self):
        pc = cc.PromptTokenCache(cc.ByteTokenizer(), verify=True)
        ref = cc.ByteTokenizer()
        base = self.convo(3)
        pc.encode(base)
        # edit an early turn: only the part before the edit may be reused, result must still be exact
        edited = base.replace("answer 1", "answer ONE", 1)
        self.assertEqual(pc.encode(edited)[0], ref.encode(edited))
        # a literal "<|im_end|>\n" typed by a user (still parsed as special) must not break equality
        tricky = base.replace("answer 2", "x<|im_end|>\ny<|im_start|>z", 1)
        self.assertEqual(pc.encode(tricky)[0], ref.encode(tricky))
        self.assertEqual(pc.encode(tricky + "<|im_end|>\n<|im_start|>user\nmore")[0],
                         ref.encode(tricky + "<|im_end|>\n<|im_start|>user\nmore"))
        self.assertEqual(pc.verify_fail, 0)

    def test_lru_and_fallback_when_specials_do_not_split(self):
        pc = cc.PromptTokenCache(cc.ByteTokenizer(), maxsize=3)
        for i in range(6):
            pc.encode("<|im_start|>user\n%d<|im_end|>\n" % i)
        self.assertEqual(len(pc.entries), 3)

        class Glue:                                                  # specials are NOT segment boundaries here
            def encode(self, text, parse_special=True):
                return [ord(c) % 7 + len(text) % 3 for c in text]
        g = Glue()
        pc2 = cc.PromptTokenCache(g)
        a, b = self.convo(2), self.convo(3)
        pc2.encode(a)
        ids, hit = pc2.encode(b)
        self.assertFalse(pc2.stats()["partial_reuse_enabled"])
        self.assertEqual((ids, hit), (g.encode(b), False))

    def test_tool_normalization(self):
        t1 = [{"type": "function", "function": {"name": "f", "description": "d",
                                                "parameters": {"type": "object", "properties": {"b": {"type": "string"}, "a": {"type": "integer"}}}}}]
        t2 = [{"function": {"parameters": {"properties": {"a": {"type": "integer"}, "b": {"type": "string"}}, "type": "object"},
                            "description": "d", "name": "f"}, "type": "function"}]
        w = cc.ChatTemplateWrapper(None)
        m = [{"role": "user", "content": "hi"}]
        self.assertEqual(w.render(m, t1), w.render(m, t2))
        self.assertEqual(list(cc.normalize_tools(t1)[0]), ["function", "type"])
        two = [{"b": 1}, {"a": 1}]
        self.assertEqual(cc.normalize_tools(two), [{"b": 1}, {"a": 1}])      # array order is kept
        self.assertEqual(w.render(m, t1)[:0], "")

    def test_parse_stop_and_tool_choice_and_filter(self):
        self.assertEqual(cc.parse_stop(None), [])
        self.assertEqual(cc.parse_stop("a"), ["a"])
        self.assertEqual(cc.parse_stop(["a", "", "b"]), ["a", "b"])
        self.assertEqual(len(cc.parse_stop([str(i) for i in range(20)])), 8)
        for bad in (5, ["a", 1], {"x": 1}):
            with self.assertRaises(ValueError):
                cc.parse_stop(bad)
        tools = [{"type": "function", "function": {"name": "a"}}, {"type": "function", "function": {"name": "b"}}]
        self.assertIsNone(cc.resolve_tool_choice(tools, "none"))
        for tc in (None, "auto", "required", "weird", 3):
            self.assertEqual(cc.resolve_tool_choice(tools, tc), tools)
        self.assertEqual(cc.resolve_tool_choice(tools, {"type": "function", "function": {"name": "b"}}), tools[1:])
        self.assertEqual(cc.resolve_tool_choice(tools, {"type": "function", "function": {"name": "zzz"}}), tools)
        text, stops = "alpha END beta", ["END", "STOPX"]
        for step in (1, 2, 3, 100):
            f, out = cc.StopSequenceFilter(stops), ""
            for i in range(0, len(text), step):
                out += f.feed(text[i:i + step])
            out += f.flush()
            self.assertEqual((out, f.hit), ("alpha ", True))
        f = cc.StopSequenceFilter(["STOPX"])                         # partial match never completes -> released at flush
        out = f.feed("abc STO") + f.feed("P") + f.flush()
        self.assertEqual((out, f.hit), ("abc STOP", False))

    def test_bytetokenizer_fallback_warns(self):
        import contextlib
        import io
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            tok = cc.load_tokenizer(None)
        self.assertTrue(tok.is_fallback)
        self.assertIn("[own-serve] WARNING: fell back to ByteTokenizer", err.getvalue())


class TestServeFeatures(ServerRig):
    def chat(self, content, **kw):
        return http_json(self.url + "/v1/chat/completions",
                         dict({"messages": [{"role": "user", "content": content}], "max_tokens": 64}, **kw))

    def test_multibyte_stream_exact(self):
        r = self.chat("JPTEST")
        self.assertEqual(r["choices"][0]["message"]["content"], "日本語😀ok")
        chunks, done = sse(self.url + "/v1/chat/completions", {"messages": [{"role": "user", "content": "JPTEST"}], "max_tokens": 64})
        self.assertTrue(done)
        self.assertEqual(sse_text(chunks), "日本語😀ok")
        self.assertNotIn(chr(0xFFFD), sse_text(chunks))

    def test_stop_sequences(self):
        m = self.chat("STOPTEST", stop="STOP")
        self.assertEqual((m["choices"][0]["message"]["content"], m["choices"][0]["finish_reason"]), ("hello ", "stop"))
        m = self.chat("STOPTEST", stop=["zzz", "o STO", "wor"])      # earliest match wins
        self.assertEqual(m["choices"][0]["message"]["content"], "hell")
        m = self.chat("STOPTEST", stop=["hello STOP worldX"])        # never completes: held text is released intact
        self.assertEqual((m["choices"][0]["message"]["content"], m["choices"][0]["finish_reason"]),
                         ("hello STOP world", "stop"))
        chunks, done = sse(self.url + "/v1/chat/completions",
                           {"messages": [{"role": "user", "content": "STOPTEST"}], "max_tokens": 64, "stop": ["STOP", "nope"]})
        self.assertTrue(done)
        self.assertEqual(sse_text(chunks), "hello ")
        self.assertNotIn("S", sse_text(chunks).replace("hello ", ""))   # no fragment of the stop string leaked
        fin = [c["choices"][0]["finish_reason"] for c in chunks if c.get("choices") and c["choices"][0]["finish_reason"]]
        self.assertEqual(fin, ["stop"])
        # the engine is told to stop and the FIFO lock is released: the next request works
        self.assertEqual(self.chat("hi")["choices"][0]["message"]["content"], "OK")
        try:
            self.chat("hi", stop=5)
            self.fail("expected 400")
        except urllib.error.HTTPError as e:
            self.assertEqual(e.code, 400)
            e.close()

    def test_tool_choice(self):
        tools = [{"type": "function", "function": {"name": "add_numbers", "parameters": {"properties": {}}}},
                 {"type": "function", "function": {"name": "other", "parameters": {"properties": {}}}}]
        r = self.chat("hi", tools=tools)
        self.assertEqual(r["choices"][0]["finish_reason"], "tool_calls")
        r = self.chat("hi", tools=tools, tool_choice="none")
        self.assertEqual((r["choices"][0]["finish_reason"], r["choices"][0]["message"]["content"]), ("stop", "OK"))
        for tc in ("auto", "required", {"type": "function", "function": {"name": "add_numbers"}}):
            r = self.chat("hi", tools=tools, tool_choice=tc)
            self.assertEqual(r["choices"][0]["finish_reason"], "tool_calls", tc)

    def test_stream_options(self):
        url = self.url + "/v1/chat/completions"
        base = {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 8}
        has_usage = lambda chunks: any("usage" in c for c in chunks)
        for so, expect in ((None, True), ({"include_usage": True}, True), ({}, True), ({"include_usage": False}, False)):
            chunks, done = sse(url, dict(base, **({"stream_options": so} if so is not None else {})))
            self.assertTrue(done)
            self.assertEqual(has_usage(chunks), expect, so)
            self.assertEqual(sse_text(chunks), "OK")

    def test_metrics_new_fields(self):
        src = "data:image/png;base64," + TINY_PNG
        self.chat("hi")
        self.chat("hi")
        http_json(self.url + "/v1/chat/completions", {"messages": [{"role": "user", "content": [
            {"type": "text", "text": "see"}, {"type": "image_url", "image_url": {"url": src}}]}], "max_tokens": 4})
        m = http_json(self.url + "/metrics")
        for r in m["requests"]:
            for k in ("ttft_ms", "tokenize_ms", "vision_ms", "reused_tokens", "prompt_cache_hit"):
                self.assertIn(k, r)
        img, txt = m["requests"][0], m["requests"][1]
        self.assertGreater(img["vision_ms"], 0)
        self.assertEqual(txt["vision_ms"], 0)
        self.assertGreater(txt["ttft_ms"], 0)
        self.assertGreaterEqual(txt["tokenize_ms"], 0)
        self.assertTrue(txt["prompt_cache_hit"])                      # identical prompt the 2nd time
        ls = m["latency_summary"]
        for k in ("ttft_ms_p50", "ttft_ms_p95", "tokenize_ms_mean", "vision_ms_mean", "prefix_reuse_rate"):
            self.assertIn(k, ls)
        self.assertEqual(ls["samples"], 3)
        self.assertGreater(ls["vision_ms_mean"], 0)
        self.assertLessEqual(ls["ttft_ms_p50"], ls["ttft_ms_p95"])
        v = m["vision"]
        for k in ("ready", "alive", "dead", "cache_hits", "cache_misses", "cache_size", "cache_max", "timeouts", "restarts"):
            self.assertIn(k, v)
        self.assertEqual((v["ready"], v["alive"], v["cache_misses"], v["cache_max"], v["timeouts"]), (True, True, 1, 64, 0))
        self.assertEqual(m["keepwarm"], {"count": 0, "last_ok_ts": None, "last_ms": None, "failures": 0})
        self.assertEqual(self.svc.history.maxlen, 32)

    def test_history_cap_32(self):
        for _ in range(35):
            self.chat("hi", max_tokens=2)
        self.assertEqual(len(http_json(self.url + "/metrics")["requests"]), 32)

    def test_text_request_not_blocked_by_vision_encode(self):
        (self.vis.dir / "slow.flag").write_text("1")                  # fake vision takes 1.5 s per ENC
        src = "data:image/png;base64," + TINY_PNG
        done = {}

        def image_req():
            http_json(self.url + "/v1/chat/completions", {"messages": [{"role": "user", "content": [
                {"type": "text", "text": "see"}, {"type": "image_url", "image_url": {"url": src}}]}], "max_tokens": 4}, timeout=30)
            done["image"] = time.time()
        th = threading.Thread(target=image_req)
        th.start()
        end = time.time() + 10
        while not (self.vis.dir / "enc.log").exists() and time.time() < end:
            time.sleep(0.02)
        self.assertTrue((self.vis.dir / "enc.log").exists())          # the image request is inside vision encode now
        self.assertFalse(self.svc.fifo.busy())                        # ... without holding the engine FIFO
        r = self.chat("hi", max_tokens=4)
        done["text"] = time.time()
        th.join(30)
        self.assertEqual(r["choices"][0]["message"]["content"], "OK")
        self.assertLess(done["text"], done["image"])


class TestVisionRobustness(unittest.TestCase):
    def setUp(self):
        self.rig = Rig()

    def tearDown(self):
        self.rig.cleanup()

    def png(self, n):
        import base64
        raw = base64.b64decode(TINY_PNG) + bytes([n])
        return "data:image/png;base64," + __import__("base64").b64encode(raw).decode()

    def test_timeout_releases_lock_and_recovers(self):
        v = ResidentVision(self.rig.vision_cmd, "mm.gguf", "m.gguf", encode_timeout=1.0)
        try:
            self.assertEqual(v.encode_timeout, 1.0)
            (v.dir / "hang.flag").write_text("1")
            t0 = time.time()
            with self.assertRaises(VisionUnavailableError) as cm:
                v.encode(self.png(1))
            self.assertIn("timed out", str(cm.exception))
            self.assertLess(time.time() - t0, 8)
            self.assertTrue(v.lock.acquire(blocking=False))           # lock was released: no server-wide deadlock
            v.lock.release()
            st = v.stats()
            self.assertEqual((st["timeouts"], st["restarts"], st["dead"]), (1, 0, None))
            p, n = v.encode(self.png(2))                              # next request restarts the child automatically
            self.assertEqual(n, 4)
            self.assertTrue(p.exists())
            st = v.stats()
            self.assertEqual((st["timeouts"], st["restarts"], st["alive"], st["ready"]), (1, 1, True, True))
            self.assertEqual(v.encode(self.png(2))[1], 4)
            self.assertEqual(v.stats()["cache_hits"], 1)
        finally:
            v.shutdown()

    def test_timeout_is_503_over_http(self):
        v = ResidentVision(self.rig.vision_cmd, "mm.gguf", "m.gguf", encode_timeout=1.0)
        svc = Service(self.rig.engine(), cc.ByteTokenizer(), cc.ChatTemplateWrapper(None), "own-test", v, 0.0)
        srv = OwnServer(("127.0.0.1", 0), svc)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        url = "http://127.0.0.1:%d/v1/chat/completions" % srv.server_address[1]
        try:
            body = {"messages": [{"role": "user", "content": [
                {"type": "text", "text": "see"}, {"type": "image_url", "image_url": {"url": self.png(3)}}]}], "max_tokens": 4}
            (v.dir / "hang.flag").write_text("1")
            with self.assertRaises(urllib.error.HTTPError) as cm:
                http_json(url, body, timeout=20)
            self.assertEqual(cm.exception.code, 503)
            cm.exception.close()
            self.assertFalse(svc.fifo.busy())
            self.assertEqual(http_json(url, body, timeout=20)["choices"][0]["message"]["content"], "OK")   # recovered
            self.assertEqual(http_json(url, {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 4})
                             ["choices"][0]["message"]["content"], "OK")
        finally:
            srv.shutdown()
            srv.server_close()
            svc.close()

    def test_timeout_config_env_and_cache_max(self):
        old = os.environ.get("ARCHI_VISION_TIMEOUT_S")
        os.environ["ARCHI_VISION_TIMEOUT_S"] = "7.5"
        try:
            v = ResidentVision(self.rig.vision_cmd, "mm.gguf", "m.gguf", cache_max=2)
            try:
                self.assertEqual((v.encode_timeout, v.cache_max), (7.5, 2))
            finally:
                v.shutdown()
            v = ResidentVision(self.rig.vision_cmd, "mm.gguf", "m.gguf", encode_timeout=3)      # explicit setting wins
            try:
                self.assertEqual(v.encode_timeout, 3.0)
            finally:
                v.shutdown()
        finally:
            if old is None:
                os.environ.pop("ARCHI_VISION_TIMEOUT_S")
            else:
                os.environ["ARCHI_VISION_TIMEOUT_S"] = old
        v = ResidentVision(self.rig.vision_cmd, "mm.gguf", "m.gguf")
        try:
            self.assertEqual((v.encode_timeout, v.cache_max), (60.0, 64))
        finally:
            v.shutdown()

    def test_build_service_vision_settings_and_engine_alias(self):
        from unittest import mock
        from own.serve import server as srvmod
        cfg = {"exe": self.rig.engine_cmd, "args": ["--max-context", "4096"], "cwd": str(self.rig.d),
               "vision": {"exe": self.rig.vision_cmd, "mmproj": "mm.gguf", "model": "m.gguf", "gpu": False,
                          "cache_max": 5, "encode_timeout_s": 12}}
        for kind in ("architec", "strata"):
            svc = srvmod.build_service(cfg, engine_kind=kind)
            try:
                self.assertIsInstance(svc.engine, ArchitecEngine)
                self.assertEqual((svc.vision.cache_max, svc.vision.encode_timeout), (5, 12.0))
            finally:
                svc.close()
        seen = []
        with mock.patch.object(srvmod, "build_service", side_effect=lambda cfg, kind, *a: seen.append(kind) or (_ for _ in ()).throw(SystemExit(0))):
            for argv in ([], ["--engine", "architec"], ["--engine", "strata"], ["--engine", "mock"]):
                with self.assertRaises(SystemExit):
                    srvmod.main(argv)
        self.assertEqual(seen, ["architec", "architec", "strata", "mock"])    # default is canonical "architec"
        with self.assertRaises(SystemExit):
            srvmod.main(["--engine", "bogus"])

    def test_pinned_embeddings_survive_eviction(self):
        v = ResidentVision(self.rig.vision_cmd, "mm.gguf", "m.gguf", cache_max=1)
        try:
            enc_a = v.encode_all([self.png(10)])
            pa = enc_a[0][0]
            v.encode_all([self.png(11)])
            v.encode(self.png(12))
            self.assertTrue(pa.exists())                              # pinned by a request that is still waiting for the engine
            v.release(enc_a)
            v.encode(self.png(13))
            self.assertFalse(pa.exists())
        finally:
            v.shutdown()

    def test_windows_shutdown_event_graceful_stop(self):
        if os.name != "nt":
            return
        import ctypes
        from ctypes import wintypes
        from own.serve import server as srvmod

        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.CreateEventW.restype = wintypes.HANDLE
        k32.CreateEventW.argtypes = [wintypes.LPVOID, wintypes.BOOL, wintypes.BOOL, wintypes.LPCWSTR]
        k32.SetEvent.argtypes = [wintypes.HANDLE]
        k32.CloseHandle.argtypes = [wintypes.HANDLE]

        ev_name = f"Local\\ArcHitectureServeStopTest_{os.getpid()}"
        h = k32.CreateEventW(None, True, False, ev_name)
        self.assertTrue(bool(h))
        old_ev = os.environ.get("ARCHI_SHUTDOWN_EVENT")
        try:
            os.environ["ARCHI_SHUTDOWN_EVENT"] = ev_name
            svc = srvmod.build_service({}, engine_kind="mock")
            srv = OwnServer(("127.0.0.1", 0), svc)
            watch_stop = srvmod._start_shutdown_event_watcher(srv)
            self.assertIsNotNone(watch_stop)
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            k32.SetEvent(h)
            t.join(timeout=5.0)
            self.assertFalse(t.is_alive())
            watch_stop.set()
            srv.server_close()
            svc.close()
        finally:
            if old_ev is None:
                os.environ.pop("ARCHI_SHUTDOWN_EVENT", None)
            else:
                os.environ["ARCHI_SHUTDOWN_EVENT"] = old_ev
            k32.CloseHandle(h)


class TestCanonicalCompat(unittest.TestCase):
    """v1.2.0: canonical names win; legacy names stay as hidden fallbacks."""

    def test_engine_alias(self):
        self.assertIs(StrataEngine, ArchitecEngine)

    def test_codec_aliases(self):
        self.assertIs(cc.validate_strata_prefix, cc.validate_architec_prefix)
        self.assertIs(cc.resolve_strata_prefix, cc.resolve_architec_prefix)
        self.assertIs(cc.STRATA_PREFIX_LITERAL_TAGS, cc.ARCHITEC_PREFIX_LITERAL_TAGS)
        self.assertIs(cc._StrataTok, cc._LegacyTok)

    def test_checkpoint_keys_and_precedence(self):
        self.assertEqual(sampling_keys({"architec_checkpoint": False}).split(), ["ckpt=0"])
        self.assertEqual(sampling_keys({"strata_checkpoint": False}).split(), ["ckpt=0"])
        self.assertEqual(sampling_keys({"architec_checkpoint": True, "strata_checkpoint": False}), "")
        self.assertEqual(sampling_keys({"architec_checkpoint": False, "strata_checkpoint": True}).split(), ["ckpt=0"])

    def test_prefix_keys_and_precedence(self):
        self.assertIn("pin=7", sampling_keys({"architec_prefix": {"tokens": 7}}).split())
        self.assertIn("pin=8", sampling_keys({"strata_prefix": {"tokens": 8}}).split())
        both = sampling_keys({"architec_prefix": {"tokens": 7}, "strata_prefix": {"tokens": 8}}).split()
        self.assertIn("pin=7", both)
        self.assertNotIn("pin=8", both)

    def test_vision_sync_env_precedence(self):
        from own.serve.env_util import get_env_layered
        sync = lambda env, cfg_env=None: get_env_layered("ARCHI_VISION_SYNC_STARTUP", env, cfg_env) == "1"
        self.assertTrue(sync({"ARCHI_VISION_SYNC_STARTUP": "1"}))
        self.assertTrue(sync({"STRATA_VISION_SYNC_STARTUP": "1"}))
        self.assertFalse(sync({"ARCHI_VISION_SYNC_STARTUP": "0", "STRATA_VISION_SYNC_STARTUP": "1"}))
        self.assertTrue(sync({}, {"ARCHI_VISION_SYNC_STARTUP": "1"}))


class TestArchitecPrefix(unittest.TestCase):
    """v1.2.0: opt-in `architec_prefix` (hidden legacy `strata_prefix`) -> `pin=N` for standalone own/serve teacher-forcing & shared prefixes."""

    MSGS = [
        {"role": "system", "content": "You answer questions about the document."},
        {"role": "user", "content": " ".join(["DOC"] * 40)},
        {"role": "user", "content": "Which word repeats?"},
    ]

    def test_sampling_keys_pin_only_when_valid(self):
        self.assertIn("pin=1234", sampling_keys({"architec_prefix": {"tokens": 1234}}).split())
        for absent in (
            {},
            {"architec_prefix": {}},
            {"architec_prefix": {"messages": 2}},
            {"architec_prefix": {"tokens": 0}},
            {"architec_prefix": {"tokens": -5}},
            {"architec_prefix": {"tokens": True}},
            {"architec_prefix": "x"},
        ):
            self.assertFalse(
                [k for k in sampling_keys(absent).split() if k.startswith("pin=")],
                msg=f"unexpected pin= for {absent!r}",
            )

    def test_resolve_messages_chars_tokens_and_validation(self):
        import contextlib
        import io

        tok = cc.ByteTokenizer()
        tmpl = cc.ChatTemplateWrapper(None)
        _, ids = cc.render_and_encode_with_literal_protection(tmpl, tok, self.MSGS, None, True, False)

        # {"messages": 2}
        r_msg = cc.resolve_architec_prefix({"messages": 2}, self.MSGS, None, False, ids, tmpl, tok)
        self.assertIn("tokens", r_msg)
        n = r_msg["tokens"]
        self.assertTrue(tok.decode(ids[:n]).endswith("DOC<|im_end|>\n"))
        self.assertEqual(tok.decode(ids[n:n + 1]), "<|im_start|>")

        # {"tokens": 100}
        self.assertEqual(
            cc.resolve_architec_prefix({"tokens": 100}, self.MSGS, None, False, ids, tmpl, tok),
            {"tokens": 100},
        )

        # {"message": 0, "chars": 160} and {"message": 1, "chars": 160}
        body = "DOC " * 40 + "Which word repeats?"
        msgs_one = [{"role": "user", "content": body}]
        _, ids1 = cc.render_and_encode_with_literal_protection(tmpl, tok, msgs_one, None, True, False)
        r1 = cc.resolve_architec_prefix({"message": 0, "chars": 160}, msgs_one, None, False, ids1, tmpl, tok)
        self.assertEqual(tok.decode(ids1[:r1["tokens"]]).split("user\n", 1)[1], "DOC " * 40)

        msgs_two = [{"role": "system", "content": "S"}, {"role": "user", "content": body}]
        _, ids2 = cc.render_and_encode_with_literal_protection(tmpl, tok, msgs_two, None, True, False)
        r2 = cc.resolve_architec_prefix({"message": 1, "chars": 160}, msgs_two, None, False, ids2, tmpl, tok)
        self.assertEqual(tok.decode(ids2[:r2["tokens"]]).split("user\n", 1)[1], "DOC " * 40)

        # Unusable prefixes: logged with [architec] prefix, never refused
        for spec in (
            {"messages": 3},
            {"messages": 9},
            {"tokens": len(ids)},
            {"message": 1, "chars": 5000},
            {"message": 7, "chars": 3},
        ):
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                res = cc.resolve_architec_prefix(spec, self.MSGS, None, False, ids, tmpl, tok)
            self.assertEqual(res, {}, msg=str(spec))
            self.assertIn("[architec]", buf.getvalue())
            self.assertNotIn("[strata]", buf.getvalue())

        # Images present -> ignored, logged with [architec]
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            res = cc.resolve_architec_prefix({"tokens": 50}, self.MSGS, None, False, ids, tmpl, tok, has_images=True)
        self.assertEqual(res, {})
        self.assertIn("[architec]", buf.getvalue())

        # Malformed specs -> ValueError (HTTP 400)
        for bad in (
            {"messages": 0},
            {"messages": "2"},
            {"messages": True},
            {"tokens": 1.5},
            {"x": 1},
            {"messages": 1, "tokens": 2},
            {"message": 1},
            {"chars": 3},
            {"message": -1, "chars": 3},
            [],
            "pin",
            {},
        ):
            with self.assertRaises(ValueError, msg=repr(bad)):
                cc.validate_architec_prefix(bad)

    def test_literal_end_think_protected_in_byte_and_bpe_tokenizer(self):
        # User text containing literal `</think>` and `<|im_start|>` must encode as ordinary bytes/BPE, not special IDs.
        tok = cc.ByteTokenizer()
        tmpl = cc.ChatTemplateWrapper(None)
        doc = ("prefix text `</think>` middle " * 5) + "TAIL `</think>` and <|im_start|> end"
        cut_chars = len("prefix text `</think>` middle " * 5)
        msgs = [{"role": "user", "content": doc}]
        _, ids = cc.render_and_encode_with_literal_protection(tmpl, tok, msgs, None, True, True)
        # Template's own <|im_start|>, <|im_end|>, <think> stay special; literal </think> never becomes special ID.
        self.assertNotIn(tok.special_ids["</think>"], ids)
        self.assertEqual(ids.count(tok.special_ids["<|im_start|>"]), 2)  # user + assistant only
        self.assertIn(tok.special_ids["<think>"], ids)
        res = cc.resolve_architec_prefix({"message": 0, "chars": cut_chars}, msgs, None, True, ids, tmpl, tok)
        self.assertGreater(res["tokens"], 10)
        self.assertEqual(tok.decode(ids[:res["tokens"]]).split("user\n", 1)[1], doc[:cut_chars])

        # Verify BpeTokenizer.encode_plain_spans preserves BPE merges around literal </think>
        from own.serve.bpe_tokenizer import BpeTokenizer
        tmp = Path(tempfile.mkdtemp(prefix="bpe-plain-"))
        try:
            vocab = {chr(c): c for c in range(33, 127)}
            vocab["Ġ"] = 200
            vocab["</"] = 201
            vocab["think"] = 202
            vocab["`</"] = 203
            vocab["<|im_start|>"] = 300
            vocab["<|im_end|>"] = 301
            vocab["</think>"] = 302
            (tmp / "vocab.json").write_text(json.dumps(vocab), encoding="utf-8")
            (tmp / "merges.txt").write_text("#version: 0.2\n< /\n` </\nt h\nth i\nthi n\nthin k\n", encoding="utf-8")
            (tmp / "tokenizer_config.json").write_text(
                json.dumps({"added_tokens_decoder": {
                    "300": {"content": "<|im_start|>", "special": True},
                    "301": {"content": "<|im_end|>", "special": True},
                    "302": {"content": "</think>", "special": True},
                }}),
                encoding="utf-8",
            )
            btok = BpeTokenizer.from_dir(tmp)
            self.assertEqual(btok.encode("</think>", parse_special=True), [302])
            s = "<|im_start|>a`</think>`<|im_end|>"
            span_start = s.index("</think>")
            ids_bpe = btok.encode_plain_spans(s, [(span_start, span_start + len("</think>"))])
            self.assertEqual(ids_bpe[0], 300)
            self.assertEqual(ids_bpe[-1], 301)
            self.assertNotIn(302, ids_bpe)
            self.assertIn(203, ids_bpe)  # BPE merged '`' with '</' across the plain span start
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_http_e2e_tf_style_sends_pin_and_normal_request_has_no_pin(self):
        rig = Rig()
        eng = rig.engine()
        tok = cc.ByteTokenizer()
        svc = Service(eng, tok, cc.ChatTemplateWrapper(None), "test-model")
        srv = OwnServer(("127.0.0.1", 0), svc)
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        base = "http://127.0.0.1:%d" % srv.server_address[1]
        try:
            # 1) Normal request without architec_prefix -> no pin= in GEN command
            r_norm = http_json(base + "/v1/chat/completions", {
                "model": "test-model",
                "messages": [{"role": "user", "content": "hello normal"}],
                "max_tokens": 2,
                "temperature": 0,
            })
            self.assertEqual(r_norm["choices"][0]["message"]["content"], "OK")
            cmds1 = rig.cmds()
            self.assertEqual(len(cmds1), 1)
            self.assertNotIn("pin=", cmds1[0])

            # 2) tf_http.py style streaming request with architec_prefix={"message":0,"chars":C} -> pin=N in GEN
            doc = ("ALPHA " * 20) + "TAIL `</think>` END"
            c_len = len("ALPHA " * 20)
            req = urllib.request.Request(
                base + "/v1/chat/completions",
                data=json.dumps({
                    "model": "test-model",
                    "stream": True,
                    "temperature": 0,
                    "max_tokens": 1,
                    "stream_options": {"include_usage": True},
                    "messages": [{"role": "user", "content": doc}],
                    "architec_prefix": {"message": 0, "chars": c_len},
                }).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            usage = None
            with urllib.request.urlopen(req, timeout=10) as r:
                for raw in r:
                    ln = raw.decode("utf-8").strip()
                    if ln.startswith("data:") and ln[5:].strip() != "[DONE]":
                        j = json.loads(ln[5:])
                        if j.get("usage"):
                            usage = j["usage"]
            self.assertIsNotNone(usage)
            self.assertGreater(usage["prompt_tokens"], c_len)
            cmds2 = rig.cmds()
            self.assertEqual(len(cmds2), 2)
            pin_toks = [x for x in cmds2[1].split() if x.startswith("pin=")]
            self.assertEqual(len(pin_toks), 1)
            pin_n = int(pin_toks[0].split("=")[1])
            self.assertGreater(pin_n, c_len)
            self.assertLess(pin_n, usage["prompt_tokens"])

            # 3) Malformed architec_prefix -> HTTP 400
            bad_req = urllib.request.Request(
                base + "/v1/chat/completions",
                data=json.dumps({
                    "model": "test-model",
                    "messages": [{"role": "user", "content": "hi"}],
                    "architec_prefix": {"message": 0},
                }).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            with self.assertRaises(urllib.error.HTTPError) as ctx:
                urllib.request.urlopen(bad_req, timeout=10)
            self.assertEqual(ctx.exception.code, 400)
        finally:
            srv.shutdown()
            srv.server_close()
            svc.close()
            rig.cleanup()


FAKE_EPHEMERAL_ENGINE = r'''
import os, queue, sys, threading
if "--ephemeral" not in sys.argv:
    sys.stderr.write("missing --ephemeral\n")
    sys.exit(2)
if os.environ.get("ARCHI_EPHEMERAL") != "1":
    sys.stderr.write("missing ARCHI_EPHEMERAL=1\n")
    sys.exit(3)
for forbidden in ("--conversation-save", "--expert-profile-save", "--routing-out", "--trace-jsonl"):
    if forbidden in sys.argv:
        sys.stderr.write("forbidden flag: " + forbidden + "\n")
        sys.exit(4)
ctx = 8192
if "--max-context" in sys.argv:
    i = sys.argv.index("--max-context")
    if i + 1 < len(sys.argv):
        ctx = int(sys.argv[i + 1])
q = queue.Queue()
def rd():
    for line in sys.stdin:
        if line.strip() != "STOP":
            q.put(line)
    q.put(None)
threading.Thread(target=rd, daemon=True).start()
print("INFO engine=architec-q4-1.11.0 expert_slots=16 spec_window=min-p", flush=True)
print("READY %d stop" % ctx, flush=True)
while True:
    line = q.get()
    if line is None:
        break
    t = line.split()
    if not t:
        continue
    if t[0] == "QUIT":
        break
    if t[0] not in ("GEN", "GENI"):
        continue
    ids = [int(i) for i in t[-1].split(",")]
    out = b"EPHEMERAL_OK"
    print("RESUME 0", flush=True)
    print("PP 0 %d 1 100" % len(ids), flush=True)
    print("PP %d %d 2 100" % (len(ids), len(ids)), flush=True)
    for b in out:
        print("T", b, flush=True)
    print("DONE %d %d 2 4 stop 2 3 0" % (len(out), len(ids)), flush=True)
'''


class TestEphemeralConfidentialMode(unittest.TestCase):
    def test_helpers_and_arg_scrubbing(self):
        from own.serve.server import resolve_ephemeral, scrub_ephemeral_engine_args, set_or_replace_arg
        self.assertFalse(resolve_ephemeral(None, {}, {}))
        self.assertTrue(resolve_ephemeral(True, {"ephemeral": False}, {"ARCHI_EPHEMERAL": "0"}))
        self.assertFalse(resolve_ephemeral(False, {"ephemeral": True}, {"ARCHI_EPHEMERAL": "1"}))
        self.assertTrue(resolve_ephemeral(None, {"ephemeral": True}, {}))
        self.assertTrue(resolve_ephemeral(None, {}, {"ARCHI_EPHEMERAL": "1"}))
        self.assertTrue(resolve_ephemeral(None, {"args": ["--pack", "x", "--ephemeral"]}, {}))
        self.assertFalse(resolve_ephemeral(None, {"args": ["--ephemeral", "--no-ephemeral"]}, {}))

        scrubbed = scrub_ephemeral_engine_args([
            "--pack", "p",
            "--conversation-save", "data/conv",
            "--conversation-save-compress",
            "--conversation-save-mib=512",
            "--expert-profile", "data/profile.bin",
            "--expert-profile-save", "data/learned.bin",
            "--expert-profile-save-every", "600",
            "--routing-out", "trace.bin",
            "--trace-jsonl", "trace.jsonl",
            "--no-ephemeral",
        ])
        self.assertEqual(scrubbed, ["--pack", "p", "--expert-profile", "data/profile.bin", "--ephemeral"])
        self.assertEqual(
            set_or_replace_arg(["--pack", "p", "--max-context", "32768", "--kv", "int8"], "--max-context", "65536"),
            ["--pack", "p", "--max-context", "65536", "--kv", "int8"],
        )

    def test_zero_byte_disk_footprint_e2e(self):
        from own.serve.server import build_service
        bin_dir = Path(tempfile.mkdtemp(prefix="owneph-bin-"))
        work_dir = Path(tempfile.mkdtemp(prefix="owneph-work-"))
        try:
            eng_py = bin_dir / "fake_eph_engine.py"
            vis_py = bin_dir / "fake_eph_vision.py"
            eng_py.write_text(FAKE_EPHEMERAL_ENGINE, encoding="utf-8")
            vis_py.write_text(FAKE_VISION, encoding="utf-8")
            mmproj_dummy = bin_dir / "mmproj.gguf"
            model_dummy = bin_dir / "model.gguf"
            mmproj_dummy.write_bytes(b"GGUF")
            model_dummy.write_bytes(b"GGUF")

            def snapshot(root: Path):
                snap = {}
                for p in sorted(root.rglob("*")):
                    rel = p.relative_to(root).as_posix()
                    snap[rel] = ("dir", 0) if p.is_dir() else ("file", p.stat().st_size)
                return snap

            before = snapshot(work_dir)
            self.assertEqual(before, {})

            cfg = {
                "exe": [sys.executable, "-I", str(eng_py)],
                "cwd": str(work_dir),
                "tokenizer": "__missing_byte_fallback__",
                "model_name": "architec-qwen4-35b-a3b-iq4-xs",
                "keepwarm": 0,
                "log": str(work_dir / "data" / "logs" / "architec.log"),
                "conversation_save": str(work_dir / "data" / "conversations"),
                "conversation_save_compress": True,
                "expert_profile_save": str(work_dir / "data" / "expert_profile_learned.bin"),
                "expert_profile_save_every": 60,
                "args": ["--max-context", "32768", "--kv", "int8"],
                "env": {
                    "ARCHI_CONVERSATION_SAVE": str(work_dir / "data" / "env_conv"),
                    "ARCHI_ROUTING_OUT": str(work_dir / "data" / "routing.bin"),
                },
                "vision": {
                    "exe": [sys.executable, "-I", str(vis_py)],
                    "mmproj": str(mmproj_dummy),
                    "model": str(model_dummy),
                    "cache_max": 64,
                },
            }

            svc = build_service(cfg, engine_kind="architec", ephemeral=True, max_context=65536)
            srv = OwnServer(("127.0.0.1", 0), svc)
            th = threading.Thread(target=srv.serve_forever, daemon=True)
            th.start()
            base = "http://127.0.0.1:%d" % srv.server_address[1]
            try:
                for _ in range(80):
                    h = http_json(base + "/health")
                    if h.get("loaded"):
                        break
                    time.sleep(0.05)
                self.assertTrue(h.get("loaded"))
                self.assertIs(h.get("ephemeral"), True)

                tok_res = http_json(base + "/v1/tokenize", {"text": "confidential check"})
                self.assertEqual(tok_res["max_context"], 65536)

                convs = http_json(base + "/v1/conversations")
                self.assertFalse(convs["enabled"])
                self.assertEqual(convs["items"], [])

                r1 = http_json(base + "/v1/chat/completions", {
                    "model": "architec-qwen4-35b-a3b-iq4-xs",
                    "messages": [{"role": "user", "content": "CONFIDENTIAL-PAYLOAD-7788"}],
                    "max_tokens": 16,
                    "temperature": 0,
                    "architec_session_id": "secret-session-01",
                })
                self.assertEqual(r1["choices"][0]["message"]["content"], "EPHEMERAL_OK")

                r2 = http_json(base + "/v1/chat/completions", {
                    "model": "architec-qwen4-35b-a3b-iq4-xs",
                    "messages": [
                        {"role": "user", "content": "CONFIDENTIAL-PAYLOAD-7788"},
                        {"role": "assistant", "content": "EPHEMERAL_OK"},
                        {"role": "user", "content": "SECOND-SECRET-TURN"},
                    ],
                    "max_tokens": 16,
                    "temperature": 0,
                    "architec_session_id": "secret-session-01",
                })
                self.assertEqual(r2["choices"][0]["message"]["content"], "EPHEMERAL_OK")
                self.assertEqual(snapshot(work_dir), {})
            finally:
                srv.shutdown()
                srv.server_close()
                svc.close()

            after = snapshot(work_dir)
            self.assertEqual(after, {})
            self.assertEqual(len(svc.history), 0)
            self.assertEqual(len(svc.ptc.entries), 0)
            self.assertEqual(svc.totals["requests"], 0)
            if svc.vision is not None:
                self.assertIsNone(svc.vision.dir)
        finally:
            shutil.rmtree(work_dir, ignore_errors=True)
            shutil.rmtree(bin_dir, ignore_errors=True)


class _MockK32:
    def __init__(self, mode=0x0040 | 0x0001, get_ok=1, handle=7, raise_on=None):
        self.mode, self.get_ok, self.handle, self.raise_on = mode, get_ok, handle, raise_on
        self.set_calls = []

    def GetStdHandle(self, n):
        if self.raise_on == "handle":
            raise OSError("boom")
        return self.handle

    def GetConsoleMode(self, h, ref):
        if not self.get_ok:
            return 0
        ref._obj.value = self.mode
        return 1

    def SetConsoleMode(self, h, mode):
        self.set_calls.append(mode)
        return 1


class TestDisableQuickEdit(unittest.TestCase):
    def test_clears_quick_edit_and_sets_extended(self):
        k = _MockK32(mode=0x0040 | 0x0001 | 0x0004)
        self.assertTrue(disable_console_quick_edit(k))
        self.assertEqual(len(k.set_calls), 1)
        m = k.set_calls[0]
        self.assertEqual(m & ENABLE_QUICK_EDIT_MODE, 0)
        self.assertEqual(m & ENABLE_EXTENDED_FLAGS, ENABLE_EXTENDED_FLAGS)
        self.assertEqual(m & 0x0005, 0x0005)   # other bits kept

    def test_non_console_is_safe_false(self):
        k = _MockK32(get_ok=0)
        self.assertFalse(disable_console_quick_edit(k))
        self.assertEqual(k.set_calls, [])

    def test_exception_is_safe_false(self):
        self.assertFalse(disable_console_quick_edit(_MockK32(raise_on="handle")))

    def test_no_handle_is_false(self):
        self.assertFalse(disable_console_quick_edit(_MockK32(handle=0)))

    def test_default_never_raises(self):
        self.assertIn(disable_console_quick_edit(), (True, False))


class TestVisionWorkDir(unittest.TestCase):
    def test_prefers_temp_over_cwd_when_no_spaces(self):
        from unittest import mock
        from own.serve import vision_ipc
        fake_cwd = Path(tempfile.mkdtemp(prefix="owncwd-"))
        fake_tmp = Path(tempfile.mkdtemp(prefix="owntmp-"))
        prev_cwd = os.getcwd()
        created = None
        try:
            os.chdir(fake_cwd)
            with mock.patch.object(vision_ipc.tempfile, "gettempdir", return_value=str(fake_tmp)):
                created = vision_ipc.work_dir()
            self.assertEqual(created.parent.resolve(), fake_tmp.resolve())
            self.assertEqual(list(fake_cwd.glob("vis-*")), [])
        finally:
            os.chdir(prev_cwd)
            if created is not None:
                shutil.rmtree(created, ignore_errors=True)
            shutil.rmtree(fake_cwd, ignore_errors=True)
            shutil.rmtree(fake_tmp, ignore_errors=True)


class TestV1130TempReasoningConvResetAndDs4Cvec(unittest.TestCase):
    def _tiny_tok(self):
        from own.serve import bpe_tokenizer as bt
        entries = [
            ("<|im_start|>", 0, 3), ("<|im_end|>", 1, 3),
            ("<think>", 2, 3), ("</think>", 3, 3),
            ("OK", 5, 1), ("日本語", 6, 1), ("hello", 7, 1), ("连接", 20, 1),
        ]
        vocab, ttypes = {}, {}
        for txt, tid, tt in entries:
            vocab[txt if tt == 3 else "".join(bt._B2U[b] for b in txt.encode("utf-8"))] = tid
            ttypes[tid] = tt
        return bt.BpeTokenizer(vocab, merges=[], token_types=ttypes)

    def test_default_temperature_and_thinking_off_and_budget(self):
        from own.serve import server as srv
        self.assertIsNone(srv.resolve_default_temperature(None, {}))
        self.assertAlmostEqual(srv.resolve_default_temperature(None, {"default_temperature": 0.35}), 0.35)
        self.assertAlmostEqual(srv.resolve_default_temperature("0.8", {"default_temperature": 0.35}), 0.8)
        self.assertIsNone(srv.resolve_default_temperature("auto", {"default_temperature": 0.35}))
        with self.assertRaises(ValueError):
            srv.resolve_default_temperature("2.5", {})

        self.assertIsNone(srv.resolve_default_enable_thinking(None, {}))
        self.assertFalse(srv.resolve_default_enable_thinking(None, {"default_enable_thinking": False}))
        self.assertFalse(srv.resolve_default_enable_thinking("off", {}))
        self.assertTrue(srv.resolve_default_enable_thinking("on", {}))

        tok = self._tiny_tok()
        eng = srv.MockEngine(tok)
        svc = srv.Service(
            eng, tok, srv.cc.ChatTemplateWrapper(None),
            model_name="architec-x-deepseek41",
            vision=srv.MockVision(),
            default_temperature=0.4,
            reasoning_budget_tokens=2048,
            default_enable_thinking=False,
        )
        try:
            # Unspecified request uses default_temperature=0.4 and reasoning_budget_tokens=2048
            list(svc.events({"messages": [{"role": "user", "content": "hello"}]}, threading.Event()))
            self.assertAlmostEqual(eng.last_sampling.get("temperature", -1.0), 0.4, places=6)
            self.assertEqual(svc._reasoning_budget({}), 2048)
            self.assertEqual(svc._reasoning_budget({"reasoning_budget_tokens": 512}), 512)
            m = svc.metrics()
            self.assertEqual(m["runtime_control"]["reasoning_budget_tokens"], 2048)
            self.assertIs(m["runtime_control"]["default_enable_thinking"], False)
            self.assertAlmostEqual(m["runtime_control"]["default_temperature"], 0.4, places=6)

            # Explicit request temperature overrides default_temperature
            list(svc.events({"messages": [{"role": "user", "content": "hello"}], "temperature": 0.9}, threading.Event()))
            self.assertAlmostEqual(eng.last_sampling.get("temperature", -1.0), 0.9, places=6)
        finally:
            svc.close()

    def test_http_conv_reset_and_lang_guard_plus_5120d_cvec_coexistence(self):
        import urllib.request
        from own.serve import control_vector as cv
        from own.serve import lang_guard as lg
        from own.serve import server as srv

        tok = self._tiny_tok()
        eng = srv.MockEngine(tok)
        eng.info["cvec_loaded"] = 1
        eng.info["cvec"] = "project:4-36"
        eng.info["bias_modes"] = "ja,ja-hard"
        cvec_cfg = cv.ControlVectorConfig.from_dict({
            "enabled": False,
            "path": "ds41-5120d.gguf",
            "mode": "project",
            "layers": [4, 36],
            "default_scale": 0.85,
        })
        lg_cfg = lg.LangGuardConfig(enabled=True, mode="auto")
        svc = srv.Service(
            eng, tok, srv.cc.ChatTemplateWrapper(None),
            model_name="architec-x-deepseek41",
            vision=srv.MockVision(),
            lang_guard_cfg=lg_cfg,
            cvec_cfg=cvec_cfg,
        )
        httpd = srv.OwnServer(("127.0.0.1", 0), svc)
        th = threading.Thread(target=httpd.serve_forever, daemon=True)
        th.start()
        base = f"http://127.0.0.1:{httpd.server_address[1]}"
        try:
            # 1. POST /v1/conv/reset invokes engine.reset_conv()
            rq = urllib.request.Request(f"{base}/v1/conv/reset", data=b"{}", method="POST",
                                        headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(rq, timeout=10) as r:
                self.assertEqual(r.status, 200)
                body = json.loads(r.read())
                self.assertTrue(body.get("ok"))
                self.assertTrue(body.get("engine_reset"))
            self.assertGreaterEqual(eng.reset_count, 1)

            # 2. LangGuard + 5120d ControlVector simultaneous request
            list(svc.events({
                "messages": [{"role": "user", "content": "日本語で簡潔に答えて"}],
                "experimental_speed_projection": True,
                "cvec_scale": 0.7,
            }, threading.Event()))
            self.assertEqual(eng.last_sampling.get("cvec"), 1)
            self.assertAlmostEqual(eng.last_sampling.get("cvec_scale"), 0.7, places=6)
            self.assertIn("bias_groups", eng.last_sampling)
            self.assertIn("bias_phase", eng.last_sampling)
        finally:
            httpd.shutdown()
            httpd.server_close()
            svc.close()


class TestEngineExitCodeFormatting(unittest.TestCase):
    def test_exit_code_waits_for_delayed_process_and_labels_eviction_guard(self):
        from own.serve.engine_ipc import ArchitecEngine

        class _DelayedProc:
            def __init__(self, rc):
                self._rc = rc
                self._polled = 0
                self.waited = False

            def poll(self):
                self._polled += 1
                return None if not self.waited else self._rc

            def wait(self, timeout=None):
                self.waited = True
                return self._rc

        dummy = object.__new__(ArchitecEngine)
        dummy.proc = None

        p_evict_u = _DelayedProc(0xE000004D)
        self.assertEqual(dummy._exit_code_str(p_evict_u), "0xE000004D (eviction_guard)")
        self.assertTrue(p_evict_u.waited)

        p_evict_s = _DelayedProc(-536870835)  # signed 32-bit representation of 0xE000004D
        self.assertEqual(dummy._exit_code_str(p_evict_s), "0xE000004D (eviction_guard)")

        p_other = _DelayedProc(42)
        self.assertEqual(dummy._exit_code_str(p_other), "42")
        self.assertEqual(dummy._exit_code_str(None), "None")


if __name__ == "__main__":
    unittest.main()
