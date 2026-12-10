# Origin: own (ArcHitecture)
# SPDX-License-Identifier: MIT
"""Wave 3c Track B tests: SlotPool, multi-slot IPC demultiplexer (fake `--serve` child), and HTTP parallel dispatch."""
import json
import re
import shutil
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from own.serve import chat_codec as cc
from own.serve import lang_guard as lg
from own.serve.engine_ipc import ArchitecEngine, EngineDied, SlotPool
from own.serve.server import MockEngine, MockVision, OwnServer, Service

# ---------------------------------------------------------------------------------------------------------------------
# SlotPool
# ---------------------------------------------------------------------------------------------------------------------


class TestSlotPool(unittest.TestCase):
    def test_acquire_release_lowest_first(self):
        p = SlotPool(4)
        self.assertEqual([p.acquire() for _ in range(4)], [0, 1, 2, 3])
        self.assertEqual(p.stats(), {"batch_slots": 4, "active_slots": 4, "waiting_slots": 0, "busy_slots": [0, 1, 2, 3]})
        p.release(2)
        p.release(0)
        self.assertEqual(p.acquire(), 0)
        self.assertEqual(p.acquire(), 2)

    def test_fifo_order_for_waiters(self):
        p = SlotPool(4)
        for _ in range(4):
            p.acquire()
        order, lock = [], threading.Lock()

        def waiter(name):
            s = p.acquire()
            with lock:
                order.append((name, s))

        ths = []
        for name in ("w5", "w6"):
            t = threading.Thread(target=waiter, args=(name,))
            t.start()
            ths.append(t)
            while p.stats()["waiting_slots"] < len(ths):   # make arrival order deterministic
                time.sleep(0.005)
        self.assertEqual(p.stats()["waiting_slots"], 2)
        p.release(3)
        time.sleep(0.3)
        self.assertEqual(order, [("w5", 3)])
        p.release(1)
        for t in ths:
            t.join(3)
        self.assertEqual(order, [("w5", 3), ("w6", 1)])
        self.assertEqual(p.stats()["waiting_slots"], 0)

    def test_cancel_while_waiting(self):
        p = SlotPool(1)
        p.acquire()
        ev, res = threading.Event(), []
        t = threading.Thread(target=lambda: res.append(p.acquire(ev)))
        t.start()
        while p.stats()["waiting_slots"] < 1:
            time.sleep(0.005)
        ev.set()
        t.join(3)
        self.assertEqual(res, [-1])
        self.assertEqual(p.stats()["waiting_slots"], 0)
        p.release(0)
        self.assertEqual(p.acquire(), 0)


# ---------------------------------------------------------------------------------------------------------------------
# ArchitecEngine multi-slot demultiplexer against a fake `--serve` child process
# ---------------------------------------------------------------------------------------------------------------------

FAKE_ENGINE = r'''
import os, sys, threading, time
out_lock = threading.Lock()
def emit(s):
    with out_lock:
        sys.stdout.write(s + "\n"); sys.stdout.flush()
logf = open(os.environ["FAKE_LOG"], "a") if os.environ.get("FAKE_LOG") else None
log_lock = threading.Lock()
def rec(s):
    if logf:
        with log_lock:
            logf.write(s + "\n"); logf.flush()
delay = float(os.environ.get("FAKE_DELAY", "0.004"))
stops = {}
def run(slot, seed, n):
    ev, produced, fin = stops[slot], 1, "length"
    for i in range(1, n):
        if ev.is_set():
            fin = "stopped"
            break
        time.sleep(delay)
        emit("BT %d %d" % (slot, seed * 1000 + i))
        produced += 1
    emit("BDONE %d %d %s 12.5" % (slot, produced, fin))
emit("INFO engine=fake-3 batch_slots=%s bias_def=1" % os.environ.get("FAKE_SLOTS", "4"))
emit("READY 8192 stop")
for line in sys.stdin:
    p = line.split()
    if not p:
        continue
    if p[0] == "BGEN":
        rec(line.strip())
        slot, n, ids = int(p[1]), int(p[2]), [int(x) for x in p[-1].split(",")]
        seed = ids[0]
        emit("RESUME 0"); emit("PP %d %d 1.0 100.0" % (len(ids), len(ids))); emit("T %d" % (seed * 1000))
        if n <= 1:
            emit("DONE 1 %d 1 1 stop 0 0 0 0 0" % len(ids)); emit("BADM %d 0" % slot)
        else:
            stops[slot] = threading.Event()
            emit("DONE 1 %d 1 0 stop 0 0 0 0 0" % len(ids)); emit("BADM %d 1" % slot)
            threading.Thread(target=run, args=(slot, seed, n), daemon=True).start()
    elif p[0] == "BSTOP":
        rec(line.strip())
        if int(p[1]) in stops:
            stops[int(p[1])].set()
    elif p[0] == "CRASH":
        os._exit(3)
    elif p[0] == "QUIT":
        break
    elif p[0].startswith("BIAS_"):
        emit("OK")
'''


class EngineBase(unittest.TestCase):
    slots = "4"
    delay = "0.004"

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        script = Path(self.tmp) / "fake_engine.py"
        script.write_text(FAKE_ENGINE, encoding="utf-8")
        self.logp = Path(self.tmp) / "log.txt"
        self.eng = ArchitecEngine([sys.executable, str(script)], [], env={"FAKE_LOG": str(self.logp), "FAKE_SLOTS": self.slots,
                                                                         "FAKE_DELAY": self.delay}, ready_timeout_s=20)
        self.eng.wait_ready(20)

    def tearDown(self):
        self.eng.close()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def log_lines(self):
        return self.logp.read_text().splitlines() if self.logp.exists() else []

    def run_one(self, seed, n, cancel=None, out=None):
        st = {}
        toks = [t for t in self.eng.generate_batch([seed, 1, 2], n, {"temperature": 0}, cancel or threading.Event(),
                                                   stats_out=st) if t is not None]
        if out is not None:
            out[seed] = (toks, st)
        return toks, st


class TestEngineBatch(EngineBase):
    def test_capability(self):
        self.assertEqual(self.eng.batch_slots, 4)
        self.assertEqual(self.eng.batch_stats(), {"batch_slots": 4, "active_slots": 0, "waiting_slots": 0, "busy_slots": []})

    def test_four_concurrent_streams_no_contamination(self):
        res = {}
        ths = [threading.Thread(target=self.run_one, args=(s, 40 + s, None, res)) for s in (1, 2, 3, 4)]
        [t.start() for t in ths]
        [t.join(20) for t in ths]
        for s in (1, 2, 3, 4):
            toks, st = res[s]
            self.assertEqual(toks, [s * 1000 + i for i in range(40 + s)], "slot stream for seed %d" % s)
            self.assertEqual((st["generated"], st["finish"], st["decode_ms"], st["prompt_tokens"]), (40 + s, "length", 12.5, 3))
        slots = sorted(int(l.split()[1]) for l in self.log_lines() if l.startswith("BGEN"))
        self.assertEqual(slots, [0, 1, 2, 3])
        self.assertEqual(self.eng.batch_stats()["active_slots"], 0)

    def test_more_requests_than_slots_queue_fifo(self):
        res = {}
        ths = [threading.Thread(target=self.run_one, args=(s, 20, None, res)) for s in range(1, 8)]
        [t.start() for t in ths]
        [t.join(30) for t in ths]
        for s in range(1, 8):
            self.assertEqual(res[s][0], [s * 1000 + i for i in range(20)])

    def test_abrupt_close_sends_bstop_and_leaves_others_untouched(self):
        res, started = {}, threading.Event()
        victim_seed = 2
        ths = [threading.Thread(target=self.run_one, args=(s, 150, None, res)) for s in (1, 3, 4)]
        [t.start() for t in ths]

        def victim():
            g = self.eng.generate_batch([victim_seed, 1, 2], 1000, {}, threading.Event())
            got = []
            for t in g:
                if t is not None:
                    got.append(t)
                if len(got) == 5:
                    started.set()
                    break
            g.close()                       # abrupt client disconnect
            res["victim"] = got

        vt = threading.Thread(target=victim)
        vt.start()
        vt.join(20)
        [t.join(30) for t in ths]
        self.assertEqual(res["victim"], [victim_seed * 1000 + i for i in range(5)])
        for s in (1, 3, 4):
            self.assertEqual(res[s][0], [s * 1000 + i for i in range(150)])
        lines = self.log_lines()
        vslot = next(int(l.split()[1]) for l in lines if l.startswith("BGEN") and l.endswith(" %d,1,2" % victim_seed))
        self.assertEqual([l for l in lines if l.startswith("BSTOP")], ["BSTOP %d" % vslot])
        self.assertEqual(self.eng.batch_stats()["active_slots"], 0)
        # the freed slot is reusable immediately and its stream is clean
        toks, st = self.run_one(9, 30)
        self.assertEqual(toks, [9000 + i for i in range(30)])
        self.assertEqual(st["generated"], 30)

    def test_cancel_event_in_decode_phase(self):
        cancel = threading.Event()
        got, st = [], {}
        for t in self.eng.generate_batch([5, 1], 1000, {}, cancel, stats_out=st):
            if t is not None:
                got.append(t)
                if len(got) == 4:
                    cancel.set()
        self.assertEqual(got[:4], [5000, 5001, 5002, 5003])
        self.assertLess(len(got), 1000)
        self.assertEqual(st["finish"], "stopped")
        self.assertTrue(any(l.startswith("BSTOP") for l in self.log_lines()))

    def test_badm_zero_single_token(self):
        t0 = time.time()
        toks, st = self.run_one(7, 1)
        self.assertEqual(toks, [7000])
        self.assertLess(time.time() - t0, 3.0)
        self.assertEqual(st["finish"], "stop")
        self.assertEqual(self.eng.batch_stats()["active_slots"], 0)
        self.assertFalse(any(l.startswith("BSTOP") for l in self.log_lines()))

    def test_cancelled_while_waiting_for_slot(self):
        # the first token is yielded while the admission lock is held -> admit one request at a time (past token #2)
        gens = []
        for s in (1, 2, 3, 4):
            g = self.eng.generate_batch([s, 1], 5000, {}, threading.Event())
            got = 0
            while got < 2:                   # PP ticks (None) also yield inside admission: count real tokens
                got += next(g) is not None
            gens.append(g)
        self.assertEqual(self.eng.batch_stats()["active_slots"], 4)
        ev, st = threading.Event(), {}
        res = []
        t = threading.Thread(target=lambda: res.append(list(self.eng.generate_batch([8, 1], 5, {}, ev, stats_out=st))))
        t.start()
        while self.eng.batch_stats()["waiting_slots"] < 1:
            time.sleep(0.005)
        ev.set()
        t.join(5)
        self.assertEqual(res, [[]])
        self.assertEqual(st["finish"], "cancelled")
        for g in gens:
            g.close()
        self.assertEqual(self.eng.batch_stats()["active_slots"], 0)

    def test_engine_crash_unblocks_all_slots(self):
        errs, ready = [], threading.Barrier(3, timeout=10)

        def consume(seed):
            try:
                n = 0
                for t in self.eng.generate_batch([seed, 1], 100000, {}, threading.Event()):
                    n += t is not None
                    if n == 3 and seed in (1, 2):
                        ready.wait()
            except EngineDied as e:
                errs.append(e)

        ths = [threading.Thread(target=consume, args=(s,)) for s in (1, 2)]
        [t.start() for t in ths]
        ready.wait()
        self.eng._send("CRASH\n")
        [t.join(15) for t in ths]
        self.assertFalse(any(t.is_alive() for t in ths))
        self.assertEqual(len(errs), 2)

    def test_control_cmd_works_during_decode(self):
        g = self.eng.generate_batch([1, 1], 3000, {}, threading.Event())
        next(g)
        self.assertTrue(self.eng.define_bias_ctx(1.0, "1-2").startswith("OK"))
        g.close()


class TestEngineLegacy(EngineBase):
    slots = "0"

    def test_no_batch(self):
        self.assertEqual(self.eng.batch_slots, 0)
        self.assertEqual(self.eng.batch_stats()["batch_slots"], 0)
        with self.assertRaises(EngineDied):
            list(self.eng.generate_batch([1], 3, {}, threading.Event()))


# ---------------------------------------------------------------------------------------------------------------------
# HTTP end-to-end with an in-process multi-slot fake engine
# ---------------------------------------------------------------------------------------------------------------------

REPLIES = {
    "A": "日本語で答えます。",
    "B": "English answer number two.",
    "C": "```python\nprint('code')\n```",
    "D": '{"kind": "json_object", "ok": true}',
    "E": '{"n": 3}',
    "F": '<tool_call>{"name": "add", "arguments": {"a": 2, "b": 3}}</tool_call>',
    "G": "こんにちは、非同期です。",
    "H": "plain english stream",
}


class FakeBatchEngine(MockEngine):
    """Multi-slot fake: reply chosen by the [Mx] marker in the prompt; per-request sampling recorded; barrier proves overlap."""

    def __init__(self, tok, slots=4, barrier=0):
        super().__init__(tok, bias_ctx=True)
        self.batch_slots = slots
        self.info["batch_slots"] = slots
        self.pool = SlotPool(slots) if slots >= 2 else None
        self.barrier = threading.Barrier(barrier, timeout=10) if barrier else None
        self.hold = threading.Event()
        self.hold.set()
        self.seen, self.mu = {}, threading.Lock()
        self.serial_calls = self.batch_calls = 0

    def batch_stats(self):
        return self.pool.stats()

    def _marker(self, ids):
        return re.findall(r"\[M([A-H])\]", self.tok.decode(list(ids)))[-1]

    def _record(self, ids, sampling):
        m = self._marker(ids)
        with self.mu:
            self.seen[m] = dict(sampling or {})
        return m

    def generate(self, ids, max_new, sampling, cancel_ev, embeddings=None):
        with self.mu:
            self.serial_calls += 1
        m = self._record(ids, sampling)
        out = self.tok.encode(REPLIES[m], parse_special=True)[:max_new]
        yield from out
        self.last = {"generated": len(out), "prompt_tokens": len(ids), "prompt_ms": 1, "decode_ms": 1, "finish": "stop",
                     "drafts_accepted": 0, "drafts_offered": 0, "reused": 0, "hits": 0, "lookups": 0}

    def generate_batch(self, ids, max_new, sampling, cancel_ev, embeddings=None, stats_out=None):
        with self.mu:
            self.batch_calls += 1
        slot = self.pool.acquire(cancel_ev)
        try:
            m = self._record(ids, sampling)
            if self.barrier is not None:
                self.barrier.wait()
            self.hold.wait(10)
            out = self.tok.encode(REPLIES[m], parse_special=True)[:max_new]
            for i, t in enumerate(out):
                if i % 3 == 0:
                    time.sleep(0.002)
                yield t
        finally:
            self.pool.release(slot)
        if stats_out is not None:
            stats_out.update({"generated": len(out), "prompt_tokens": len(ids), "prompt_ms": 2, "decode_ms": 3,
                              "finish": "stop", "drafts_accepted": 0, "drafts_offered": 0, "reused": 0, "hits": 0,
                              "lookups": 0})


def _call(url, payload=None):
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        b = e.read()
        e.close()
        return e.code, json.loads(b)


def _sse(url, payload):
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    content, usage, finish = [], None, None
    with urllib.request.urlopen(req, timeout=30) as r:
        for raw in r:
            line = raw.decode("utf-8").strip()
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            c = json.loads(line[6:])
            if c.get("usage"):
                usage = c["usage"]
            for ch in c.get("choices", []):
                content.append(ch["delta"].get("content") or "")
                finish = ch.get("finish_reason") or finish
    return "".join(content), usage, finish


def _msg(marker, text):
    return [{"role": "user", "content": "%s [M%s]" % (text, marker)}]


class HttpBase(unittest.TestCase):
    slots = 4
    barrier = 0

    def setUp(self):
        self.tok = cc.ByteTokenizer()
        self.eng = FakeBatchEngine(self.tok, self.slots, self.barrier)
        cfg = lg.LangGuardConfig.from_dict({"enabled": True, "mode": "auto"})
        self.svc = Service(self.eng, self.tok, cc.ChatTemplateWrapper(None), "own-test", MockVision(), 0.0, lang_guard_cfg=cfg)
        self.srv = OwnServer(("127.0.0.1", 0), self.svc)
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        self.url = "http://127.0.0.1:%d" % self.srv.server_address[1]

    def tearDown(self):
        self.srv.shutdown()
        self.srv.server_close()
        self.svc.close()

    def chat(self, **kw):
        return _call(self.url + "/v1/chat/completions", dict({"max_tokens": 200}, **kw))

    def run_parallel(self, jobs):
        res, ths = {}, []

        def go(name, fn):
            try:
                res[name] = fn()
            except Exception as e:      # surfaced by assertions below
                res[name] = e
        for name, fn in jobs.items():
            t = threading.Thread(target=go, args=(name, fn))
            t.start()
            ths.append(t)
        [t.join(30) for t in ths]
        for k, v in res.items():
            self.assertNotIsInstance(v, Exception, "%s: %r" % (k, v))
        return res


class TestHttpParallelDispatch(HttpBase):
    barrier = 4

    def test_four_concurrent_mixed_requests_no_mixup(self):
        s = self.svc
        rs = {"type": "json_object"}
        tools = [{"type": "function", "function": {"name": "add", "parameters": {"type": "object"}}}]
        jobs = {
            "A": lambda: _sse(self.url + "/v1/chat/completions", {"messages": _msg("A", "日本語で説明して"), "stream": True,
                                                               "max_tokens": 200}),
            "B": lambda: self.chat(messages=_msg("B", "Explain in English please"), temperature=0.3),
            "D": lambda: self.chat(messages=_msg("D", "日本語でJSONを返して"), response_format=rs),
            "F": lambda: self.chat(messages=_msg("F", "add 2 and 3"), tools=tools),
        }
        res = self.run_parallel(jobs)
        self.assertEqual(self.eng.batch_calls, 4)
        self.assertEqual(self.eng.serial_calls, 0)
        # output integrity
        text, usage, finish = res["A"]
        self.assertEqual(text, REPLIES["A"])
        self.assertEqual(usage["completion_tokens"], len(self.tok.encode(REPLIES["A"])))
        code, b = res["B"]
        self.assertEqual(b["choices"][0]["message"]["content"], REPLIES["B"])
        self.assertEqual(b["usage"]["completion_tokens"], len(self.tok.encode(REPLIES["B"])))
        self.assertEqual(json.loads(res["D"][1]["choices"][0]["message"]["content"]), {"kind": "json_object", "ok": True})
        f = res["F"][1]["choices"][0]
        self.assertEqual(f["finish_reason"], "tool_calls")
        self.assertEqual(json.loads(f["message"]["tool_calls"][0]["function"]["arguments"]), {"a": 2, "b": 3})
        # per-request prompt accounting differs per request
        self.assertNotEqual(b["usage"]["prompt_tokens"], res["F"][1]["usage"]["prompt_tokens"])
        # independent per-request engine sampling
        seen = self.eng.seen
        self.assertIn("bias_phase", seen["A"])                        # Japanese -> guard plan sent to the engine
        self.assertNotIn("bias_phase", seen["B"])                     # English -> none
        self.assertEqual(seen["B"].get("temperature"), 0.3)
        self.assertNotIn("temperature", {k for k, v in seen["A"].items() if v is not None})
        self.assertNotIn("bias_ctx_pen", seen["D"])                   # structured JSON never gets the ctx penalty
        self.assertNotIn("bias_ctx_pen", seen["B"])
        self.assertTrue(s.metrics()["runtime_control"]["lang_guard"]["registered"])

    def test_request_logs_are_per_request(self):
        self.run_parallel({
            "B": lambda: self.chat(messages=_msg("B", "Explain in English please")),
            "H": lambda: self.chat(messages=_msg("H", "hello there friend")),
            "G": lambda: self.chat(messages=_msg("G", "日本語で教えてください")),
            "C": lambda: self.chat(messages=_msg("C", "Write python code to print"), lang_guard="off"),
        })
        hist = self.svc.metrics()["requests"]
        self.assertEqual(len(hist), 4)
        by_out = sorted(r["output_tokens"] for r in hist)
        self.assertEqual(by_out, sorted(len(self.tok.encode(REPLIES[m])) for m in "BHGC"))
        for r in hist:
            self.assertEqual(r["decode_ms"], 3)


class TestHttpParallelMore(HttpBase):
    barrier = 4

    def test_schema_code_ja_sse_en(self):
        schema = {"type": "json_schema", "json_schema": {"name": "n", "schema": {"type": "object", "required": ["n"]}}}
        res = self.run_parallel({
            "E": lambda: self.chat(messages=_msg("E", "日本語で数を返して"), response_format=schema),
            "C": lambda: self.chat(messages=_msg("C", "Write python code"), lang_guard="off"),
            "G": lambda: self.chat(messages=_msg("G", "日本語で挨拶して")),
            "H": lambda: _sse(self.url + "/v1/chat/completions", {"messages": _msg("H", "say hi"), "stream": True}),
        })
        self.assertEqual(json.loads(res["E"][1]["choices"][0]["message"]["content"]), {"n": 3})
        self.assertEqual(res["C"][1]["choices"][0]["message"]["content"], REPLIES["C"])
        self.assertEqual(res["G"][1]["choices"][0]["message"]["content"], REPLIES["G"])
        self.assertEqual(res["H"][0], REPLIES["H"])
        seen = self.eng.seen
        self.assertIn("bias_phase", seen["G"])
        self.assertNotIn("bias_phase", seen["C"])
        self.assertNotIn("bias_phase", seen["H"])
        self.assertNotIn("bias_ctx_pen", seen["E"])


class TestHttpMetricsInFlight(HttpBase):
    def test_metrics_report_active_slots(self):
        self.eng.hold.clear()
        out = {}
        ths = [threading.Thread(target=lambda m=m: out.__setitem__(m, self.chat(messages=_msg(m, "hi")))) for m in "BHCG"]
        [t.start() for t in ths]
        end = time.time() + 10
        m = {}
        while time.time() < end:
            m = _call(self.url + "/metrics")[1]
            if m["active_slots"] == 4:
                break
            time.sleep(0.02)
        self.assertEqual((m["batch_slots"], m["batch_enabled"], m["active_slots"], m["waiting_slots"]), (4, True, 4, 0))
        self.assertEqual(m["live"]["active_slots"], 4)
        self.assertIn(m["live"]["state"], ("busy", "generating", "reading"))
        self.assertIn("engine", m)
        self.assertIn("latency_summary", m)
        h = _call(self.url + "/health")[1]
        self.assertEqual((h["loaded"], h["batch_slots"], h["active_slots"]), (True, 4, 4))
        self.eng.hold.set()
        [t.join(20) for t in ths]
        self.assertTrue(all(v[0] == 200 for v in out.values()))
        m = _call(self.url + "/metrics")[1]
        self.assertEqual((m["active_slots"], m["live"]["state"]), (0, "idle"))
        self.assertEqual(m["totals"]["requests"], 4)

    def test_logprobs_falls_back_to_serial(self):
        self.chat(messages=_msg("B", "hi"), logprobs=True)
        self.assertEqual((self.eng.serial_calls, self.eng.batch_calls), (1, 0))


class TestHttpBackwardCompat(HttpBase):
    slots = 0

    def test_serial_path_and_metrics(self):
        code, b = self.chat(messages=_msg("B", "Explain in English"))
        self.assertEqual(code, 200)
        self.assertEqual(b["choices"][0]["message"]["content"], REPLIES["B"])
        self.assertEqual((self.eng.serial_calls, self.eng.batch_calls), (1, 0))
        m = _call(self.url + "/metrics")[1]
        self.assertEqual((m["batch_slots"], m["batch_enabled"], m["active_slots"], m["waiting_slots"]), (0, False, 0, 0))
        for k in ("engine", "live", "requests", "totals", "latency_summary", "keepwarm", "queued"):
            if k != "queued":
                self.assertIn(k, m)
        self.assertIn("queued", m["live"])
        self.assertEqual(_call(self.url + "/health")[1], {"loaded": True, "status": "ok"})

    def test_plain_mock_engine_has_no_batch(self):
        eng = MockEngine(self.tok)
        svc = Service(eng, self.tok, cc.ChatTemplateWrapper(None), "m", MockVision())
        try:
            m = svc.metrics()
            self.assertEqual((m["batch_slots"], m["batch_enabled"]), (0, False))
            self.assertTrue(any(e[0] == "done" for e in svc.events({"messages": _msg("B", "x")}, threading.Event())))
        finally:
            svc.close()


class TestBatchDisconnectAndWrapUp(unittest.TestCase):
    def test_closed_events_generator_closes_engine_generator(self):
        tok = cc.ByteTokenizer()
        eng = FakeBatchEngine(tok, 4)
        svc = Service(eng, tok, cc.ChatTemplateWrapper(None), "t", MockVision())
        try:
            g = svc.events({"messages": _msg("B", "hello"), "max_tokens": 100}, threading.Event())
            next(g)
            next(g)
            g.close()
            self.assertEqual(eng.pool.stats()["active_slots"], 0)
            self.assertEqual(svc.metrics()["live"]["state"], "idle")
        finally:
            svc.close()

    def test_reasoning_budget_wrapup_runs_two_batch_segments(self):
        tok = cc.ByteTokenizer()

        class Thinker(FakeBatchEngine):
            def generate_batch(self, ids, max_new, sampling, cancel_ev, embeddings=None, stats_out=None):
                with self.mu:
                    self.batch_calls += 1
                    n = self.batch_calls
                slot = self.pool.acquire(cancel_ev)
                try:
                    if n == 1:                     # endless thinking until cancelled
                        for i in range(10000):
                            if cancel_ev.is_set():
                                break
                            yield tok.encode("t")[0]
                    else:
                        for t in tok.encode("final"):
                            yield t
                finally:
                    self.pool.release(slot)
                if stats_out is not None:
                    stats_out.update({"generated": 1, "finish": "stop", "decode_ms": 1, "prompt_ms": 1})

        class Tmpl(cc.ChatTemplateWrapper):
            def render(self, *a, **k):
                return super().render(*a, **k) + "<think>"

        eng = Thinker(tok, 4)
        svc = Service(eng, tok, Tmpl(None), "t", MockVision(), reasoning_budget_tokens=5)
        try:
            evs = list(svc.events({"messages": _msg("B", "think"), "max_tokens": 200}, threading.Event()))
            self.assertEqual(eng.batch_calls, 2)
            self.assertEqual(eng.pool.stats()["active_slots"], 0)
            self.assertTrue(any(e[0] == "done" for e in evs))
        finally:
            svc.close()


if __name__ == "__main__":
    unittest.main()
