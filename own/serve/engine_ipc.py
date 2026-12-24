# Origin: own (ArcHitecture)
# SPDX-License-Identifier: MIT
"""ArchitecEngine: line-protocol IPC to a resident `architec --serve` child (INFO/READY/GEN/GENI/PP/T/DONE/STOP;
multi-slot: BGEN/BGENI/BADM/BT/BDONE/BSTOP/YIELDED when INFO reports batch_slots >= 2)."""
import collections
import json
import os
import queue
import subprocess
import threading
import time
from pathlib import Path


class EngineDied(RuntimeError):
    pass


class EngineStarting(RuntimeError):
    pass


class SlotPool:
    """Thread-safe pool of slots 0..n-1 with a strict FIFO wait queue."""

    def __init__(self, n_slots):
        self.n = max(0, int(n_slots))
        self._cv = threading.Condition()
        self._busy = set()
        self._waiters = collections.deque()          # tickets (objects), arrival order

    def _free_slot(self):
        for i in range(self.n):
            if i not in self._busy:
                return i
        return -1

    def acquire(self, cancel_ev=None):
        """Lowest free slot, or -1 if `cancel_ev` was set while waiting."""
        with self._cv:
            if not self._waiters:
                s = self._free_slot()
                if s >= 0:
                    self._busy.add(s)
                    return s
            ticket = object()
            self._waiters.append(ticket)
            try:
                while True:
                    if cancel_ev is not None and cancel_ev.is_set():
                        self._waiters.remove(ticket)
                        self._cv.notify_all()
                        return -1
                    if self._waiters[0] is ticket:
                        s = self._free_slot()
                        if s >= 0:
                            self._waiters.popleft()
                            self._busy.add(s)
                            self._cv.notify_all()
                            return s
                    self._cv.wait(0.1)
            except BaseException:
                if ticket in self._waiters:
                    self._waiters.remove(ticket)
                    self._cv.notify_all()
                raise

    def release(self, slot):
        with self._cv:
            self._busy.discard(slot)
            self._cv.notify_all()

    def stats(self):
        with self._cv:
            return {"batch_slots": self.n, "active_slots": len(self._busy), "waiting_slots": len(self._waiters),
                    "busy_slots": sorted(self._busy)}


def _num(v):
    for f in (int, float):
        try:
            return f(v)
        except ValueError:
            pass
    return v


def sampling_keys(s):
    """OpenAI-style sampling dict -> ' k=v ...' string for the GEN line (leading space; empty if none)."""
    k = []
    t = s.get("temperature")
    if t is not None and t > 0:
        k.append("temperature=%g" % t)
    p = s.get("top_p")
    if p is not None and p < 1:
        k.append("top_p=%g" % p)
    tk = s.get("top_k")
    if tk is not None:
        k.append("top_k=%d" % (64 if tk <= 0 else min(int(tk), 64)))
    mp = s.get("min_p")
    if mp is not None and 0 < mp <= 1:
        k.append("min_p=%g" % mp)
    tns = s.get("top_nsigma")
    if tns is not None and float(tns) > 0.0:   # off (None / <= 0): nothing is added, the line is byte-identical
        k.append("top_nsigma=%g" % float(tns))
    pen = False
    for src, key, neutral in (("repetition_penalty", "penalty_repeat", 1.0), ("frequency_penalty", "penalty_freq", 0.0),
                              ("presence_penalty", "penalty_present", 0.0)):
        v = s.get(src)
        if v is not None and v != neutral:
            k.append("%s=%g" % (key, v))
            pen = True
    if pen:
        k.append("penalty_last_n=%d" % int(s.get("penalty_last_n") or 64))
    sd = s.get("seed")
    if sd is not None and sd > 0:
        k.append("seed=%d" % int(sd))
    ckpt = s.get("architec_checkpoint")
    if ckpt is None:
        ckpt = s.get("strata_checkpoint")
    if ckpt is False:
        k.append("ckpt=0")
    prefix = s.get("architec_prefix")
    if prefix is None:
        prefix = s.get("strata_prefix")
    if isinstance(prefix, dict):
        pn = prefix.get("tokens")
        if isinstance(pn, int) and not isinstance(pn, bool) and pn > 0:
            k.append("pin=%d" % pn)
    lb = s.get("logit_bias")
    if isinstance(lb, dict) and lb:
        pairs = []
        for tid, val in lb.items():
            try:
                itid = int(tid)
                fval = float(val)
            except (TypeError, ValueError):
                continue
            pairs.append("%d:%g" % (itid, fval))
        if pairs:
            k.append("logit_bias=%s" % ",".join(pairs))
    elif isinstance(lb, str) and lb.strip():
        k.append("logit_bias=%s" % lb.strip())
    bg = s.get("bias_groups")
    bcp = s.get("bias_ctx_pen")
    if bg or bcp:
        if bg:
            k.append("bias_groups=%s" % bg)
        if bcp:
            k.append("bias_ctx_pen=%s" % bcp)
        ba = s.get("bias_allow")
        if ba:
            k.append("bias_allow=%s" % ba)
        bp = s.get("bias_phase")
        if bp:
            k.append("bias_phase=%s" % bp)
        bce = s.get("bias_code_exempt")
        if bce is not None:
            k.append("bias_code_exempt=%d" % (1 if bce else 0))
        brr = s.get("bias_relax_run")
        if brr is not None:
            k.append("bias_relax_run=%d" % max(0, int(brr)))
    cv = s.get("cvec")
    if cv is not None:
        k.append("cvec=%d" % (1 if int(cv) != 0 else 0))
    cvs = s.get("cvec_scale")
    if cvs is not None:
        k.append("cvec_scale=%g" % float(cvs))
    cvs2 = s.get("cvec_scale2")
    if cvs2 is not None:
        k.append("cvec_scale2=%g" % float(cvs2))
    mtt = s.get("max_think_tokens")
    if mtt is not None and int(mtt) > 0:
        k.append("max_think_tokens=%d" % int(mtt))
    tsid = s.get("think_start_id")
    if tsid is not None and int(tsid) >= 0:
        k.append("think_start_id=%d" % int(tsid))
    teid = s.get("think_end_id")
    if teid is not None and int(teid) >= 0:
        k.append("think_end_id=%d" % int(teid))
    tcids = s.get("think_close_ids")
    if tcids:
        if isinstance(tcids, (list, tuple)):
            tc_s = ",".join(str(int(x)) for x in tcids if int(x) >= 0)
        else:
            tc_s = str(tcids).strip()
        if tc_s:
            k.append("think_close_ids=%s" % tc_s)
    return (" " + " ".join(k)) if k else ""


class ArchitecEngine:
    def __init__(self, exe, args, cwd=None, log=None, env=None, ready_timeout_s=900.0, silence_s=0.0, winjob=None):
        base = [str(x) for x in (exe if isinstance(exe, (list, tuple)) else [exe])]
        self.exe_path = Path(base[-1])
        self.cmd = base + ["--serve"] + [str(a) for a in args]
        self.args, self.cwd, self.env = [str(a) for a in args], cwd, env
        self.log_path, self.ready_timeout_s, self.silence_s, self.winjob = log, ready_timeout_s, silence_s, winjob
        self.info, self.max_context, self.can_stop, self.known_ctx = {}, 0, False, 0
        self.progress = self.progress_total = 0
        self.progress_ms = 0.0
        self.prefill_tok_s_mean = 0.0
        self.reused, self.last = 0, {}
        self.proc = None
        self.lock = threading.Lock()
        self.ready = threading.Event()
        self.error = None
        self._q = queue.Queue()
        self._write_lock = threading.Lock()
        self._batch_lock = threading.Lock()
        self._slot_pool = None
        self._slot_queues = {}
        self._start()

    @property
    def batch_slots(self):
        try:
            n = int(self.info.get("batch_slots", 0) or 0)
        except (TypeError, ValueError):
            return 0
        return n if n >= 2 else 0

    def _ensure_batch_init(self):
        """Create the SlotPool + per-slot queues once INFO reports batch_slots >= 2. Returns True if batch is active."""
        n = self.batch_slots
        if n < 2:
            return False
        with self._batch_lock:
            if self._slot_pool is None:
                self._slot_queues = {i: queue.Queue() for i in range(n)}
                self._slot_pool = SlotPool(n)
        return True

    def batch_stats(self):
        pool = self._slot_pool
        if pool is None:
            return {"batch_slots": 0, "active_slots": 0, "waiting_slots": 0, "busy_slots": []}
        return pool.stats()

    def _start(self):
        try:
            b = json.loads((self.exe_path.parent / "BUILD.json").read_text(encoding="utf-8"))
            self.info["version"] = str(b.get("version") or "")
        except Exception:
            self.info.setdefault("version", "")
        for i, a in enumerate(self.args):
            if a == "--max-context" and i + 1 < len(self.args):
                try:
                    self.known_ctx = int(self.args[i + 1])
                except ValueError:
                    pass
        self.max_context, self.error = 0, None
        self.ready.clear()
        self.info.pop("batch_slots", None)
        self._slot_pool, self._slot_queues = None, {}
        self._q = queue.Queue()
        logf = None
        if self.log_path:
            logf = open(self.log_path, "a", encoding="utf-8", errors="replace")
            logf.write("[architec] %s engine started: %s\n" % (time.strftime("%Y-%m-%d %H:%M:%S"), " ".join(self.cmd)))
            logf.flush()
        proc_env = None if self.env is None else {**os.environ, **{str(k): str(v) for k, v in self.env.items()}}
        cflags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if (os.name == "nt" and os.environ.get("ARCHI_NO_WINDOW") == "1") else 0
        self.proc = subprocess.Popen(self.cmd, cwd=self.cwd, env=proc_env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=logf if logf else subprocess.DEVNULL, text=True, encoding="utf-8",
                                     errors="replace", bufsize=1, creationflags=cflags)
        if logf:
            logf.close()
        if self.winjob:
            self.winjob.assign(self.proc)
        threading.Thread(target=self._reader, args=(self.proc, self._q), daemon=True).start()
        threading.Thread(target=self._wait_ready, args=(self.proc, self._q), daemon=True).start()

    def _reader(self, proc, q):
        """stdout demultiplexer: BT/BDONE/YIELDED -> per-slot queues (batch mode); everything else -> q."""
        try:
            for line in proc.stdout:
                line = line.rstrip("\r\n")
                sq = self._slot_queues
                if sq and line.startswith(("BT ", "BDONE ", "YIELDED ")):
                    t = line.split()
                    try:
                        dq = sq.get(int(t[1]))
                        if dq is None:
                            continue
                        if t[0] == "BT":
                            dq.put(("BT", int(t[2])))
                        elif t[0] == "BDONE":
                            dq.put(("BDONE", int(t[2]), t[3], float(t[4])))
                        else:
                            dq.put(("YIELDED", int(t[2])))
                    except (ValueError, IndexError):
                        pass
                    continue
                q.put(line)
        except Exception:
            pass
        q.put(None)
        for dq in list(self._slot_queues.values()):
            dq.put(None)

    def _wait_ready(self, proc, q):
        deadline = time.time() + self.ready_timeout_s
        while True:
            try:
                line = q.get(timeout=max(0.05, min(0.5, deadline - time.time())))
            except queue.Empty:
                if time.time() >= deadline:
                    self.error = "ready timeout %.0fs" % self.ready_timeout_s
                    self._kill()
                    return
                continue
            if line is None:
                self.error = "engine exited before READY (rc=%s)" % self._exit_code_str(proc)
                return
            tok = line.split()
            if not tok:
                continue
            if tok[0] == "INFO":
                for kv in tok[1:]:
                    if "=" in kv:
                        k, v = kv.split("=", 1)
                        self.info[k] = _num(v)
                if "engine" in self.info:
                    self.info["version"] = str(self.info["engine"])
                self._ensure_batch_init()
            elif tok[0] == "READY":
                self.max_context = int(tok[1]) if len(tok) > 1 and tok[1].isdigit() else self.known_ctx
                self.can_stop = "stop" in tok[2:]
                self.known_ctx = self.max_context
                self.ready.set()
                return

    def _kill(self):
        try:
            if self.proc and self.proc.poll() is None:
                self.proc.kill()
        except Exception:
            pass

    def wait_ready(self, timeout=None):
        """Block until READY; raise EngineDied on early exit / timeout, EngineStarting if `timeout` elapses."""
        end = None if timeout is None else time.time() + timeout
        while not self.ready.is_set():
            if self.error:
                raise EngineDied(self.error)
            if end is not None and time.time() > end:
                raise EngineStarting("engine not ready")
            time.sleep(0.02)
        return self

    def _exit_code_str(self, proc=None):
        """Return exit code string after a brief wait so pipe-EOF never masks Windows exit codes as None."""
        p = proc if proc is not None else self.proc
        if p is None:
            return "None"
        rc = p.poll()
        if rc is None:
            try:
                rc = p.wait(timeout=1.5)
            except Exception:
                rc = p.poll()
        if isinstance(rc, int) and (rc == 0xE000004D or (rc < 0 and (rc & 0xFFFFFFFF) == 0xE000004D)):
            return "0xE000004D (eviction_guard)"
        return str(rc)

    def alive(self):
        return bool(self.proc and self.proc.poll() is None)

    def _send(self, line):
        try:
            with self._write_lock:
                self.proc.stdin.write(line)
                self.proc.stdin.flush()
        except Exception as e:
            raise EngineDied("engine stdin closed: %s" % e)

    def _control_cmd(self, cmd_line, timeout_s=15.0):
        """Send a synchronous control command between requests and await OK / ERR."""
        if not self.ready.is_set():
            raise EngineDied(self.error) if self.error else EngineStarting("engine is starting")
        with self.lock:
            while True:
                try:
                    self._q.get_nowait()
                except queue.Empty:
                    break
            self._send(cmd_line.rstrip("\r\n") + "\n")
            deadline = time.time() + timeout_s
            while True:
                rem = deadline - time.time()
                if rem <= 0:
                    raise EngineDied("control command timeout: %s" % cmd_line.split()[0])
                try:
                    line = self._q.get(timeout=min(0.5, rem))
                except queue.Empty:
                    continue
                if line is None:
                    self.error = "engine exited (rc=%s)" % self._exit_code_str()
                    raise EngineDied(self.error)
                t = line.split()
                if not t:
                    continue
                if t[0] == "OK":
                    return line
                if t[0] == "ERR":
                    raise ValueError(" ".join(t[1:]) or "engine control error")

    def define_bias_group(self, name, penalty, id_ranges):
        return self._control_cmd("BIAS_DEF %s %g %s" % (name, float(penalty), id_ranges or "-"))

    def define_bias_meta(self, think_end=-1, fence="-", bt1="-", bt2="-", think_start=None, ends_ja=None):
        cmd = "BIAS_META think_end=%d fence=%s bt1=%s bt2=%s" % (int(think_end), fence or "-", bt1 or "-", bt2 or "-")
        if think_start is not None:
            cmd += " think_start=%d" % int(think_start)
        if ends_ja is not None:
            cmd += " ends_ja=%s" % (ends_ja or "-")
        return self._control_cmd(cmd)

    def define_bias_ctx(self, penalty, ranges):
        return self._control_cmd("BIAS_CTX %g %s" % (float(penalty), ranges or "-"))

    def clear_bias_groups(self):
        return self._control_cmd("BIAS_CLEAR")

    def reset_conv(self):
        """Reset conversation KV/checkpoints and restore initial STRP L1 core when supported."""
        return self._control_cmd("RESET")

    def generate(self, ids, max_new, sampling, cancel_ev, embeddings=None):
        """Yields token ids (int) and None (progress / keep-alive tick). One request at a time (self.lock)."""
        if not self.ready.is_set():
            raise EngineDied(self.error) if self.error else EngineStarting("engine is starting")
        with self.lock:
            while True:  # drop stale lines left by an earlier aborted request
                try:
                    self._q.get_nowait()
                except queue.Empty:
                    break
            keys = sampling_keys(sampling or {})
            idstr = ",".join(str(i) for i in ids)
            if embeddings:
                self._send("GENI %d%s %s %s\n" % (max_new, keys, embeddings, idstr))
            else:
                self._send("GEN %d%s %s\n" % (max_new, keys, idstr))
            self.reused = 0
            stopped, last_tick = False, time.time()
            while True:
                if cancel_ev is not None and cancel_ev.is_set() and not stopped:
                    stopped = True
                    self._send("STOP\n")
                try:
                    line = self._q.get(timeout=0.5)
                except queue.Empty:
                    if time.time() - last_tick >= 10.0:
                        last_tick = time.time()
                        yield None
                    continue
                if line is None:
                    self.error = "engine exited (rc=%s)" % self._exit_code_str()
                    raise EngineDied(self.error)
                t = line.split()
                if not t:
                    continue
                c = t[0]
                last_tick = time.time()
                if c == "T" and len(t) > 1:
                    if not stopped:
                        yield int(t[1])
                elif c == "PP" and len(t) >= 3:
                    self.progress, self.progress_total = int(t[1]), int(t[2])
                    if len(t) > 3:
                        self.progress_ms = float(t[3])
                    if len(t) > 4:
                        self.prefill_tok_s_mean = float(t[4])
                    yield None
                elif c == "RESUME" and len(t) > 1:
                    self.reused = int(t[1])
                elif c == "DONE":
                    f = t[1:]

                    def g(i, d=0):
                        return _num(f[i]) if len(f) > i else d
                    self.last = {"generated": g(0), "prompt_tokens": g(1), "prompt_ms": g(2), "decode_ms": g(3),
                                 "finish": f[4] if len(f) > 4 else "stop", "drafts_accepted": g(5), "drafts_offered": g(6),
                                 "reused": g(7, self.reused), "hits": g(8), "lookups": g(9)}
                    if self.last["finish"] == "nonfinite":
                        raise ValueError("engine produced non-finite logits")
                    return
                elif c == "ERR":
                    raise ValueError(" ".join(t[1:]) or "engine error")

    @staticmethod
    def _parse_done(f, reused_default=0):
        def g(i, d=0):
            return _num(f[i]) if len(f) > i else d
        return {"generated": g(0), "prompt_tokens": g(1), "prompt_ms": g(2), "decode_ms": g(3),
                "finish": f[4] if len(f) > 4 else "stop", "drafts_accepted": g(5), "drafts_offered": g(6),
                "reused": g(7, reused_default), "hits": g(8), "lookups": g(9)}

    def _abort_admission(self, timeout_s=30.0):
        """Caller holds self.lock: cancel an in-flight BGEN admission and drain until BADM/ERR/EOF."""
        try:
            self._send("STOP\n")
        except EngineDied:
            return
        deadline = time.time() + timeout_s
        while time.time() < deadline:
            try:
                line = self._q.get(timeout=0.5)
            except queue.Empty:
                continue
            if line is None:
                return
            t = line.split()
            if t and t[0] in ("BADM", "ERR"):
                return

    def generate_batch(self, ids, max_new, sampling, cancel_ev, embeddings=None, stats_out=None):
        """Multi-slot variant of generate(): yields token ids (int) / None (tick). Concurrent callers each own a slot;
        only the admission (BGEN -> BADM) is serialized. Per-request stats go to `stats_out` (and `self.last`)."""
        if not self.ready.is_set():
            raise EngineDied(self.error) if self.error else EngineStarting("engine is starting")
        if not self._ensure_batch_init():
            raise EngineDied("engine does not support batch mode")
        slot = self._slot_pool.acquire(cancel_ev)
        if slot < 0:
            if stats_out is not None:
                stats_out.clear()
                stats_out.update({"generated": 0, "finish": "cancelled"})
            return
        sq = self._slot_queues[slot]
        st = {"generated": 0, "prompt_tokens": len(ids), "prompt_ms": 0, "decode_ms": 0, "finish": "stop",
              "drafts_accepted": 0, "drafts_offered": 0, "reused": 0, "hits": 0, "lookups": 0}
        n_yield = 0
        try:
            while True:
                try:
                    sq.get_nowait()
                except queue.Empty:
                    break
            keys = sampling_keys(sampling or {})
            idstr = ",".join(str(i) for i in ids)
            continued, admitted = False, False
            first_tokens = []
            with self.lock:
                while True:
                    try:
                        self._q.get_nowait()
                    except queue.Empty:
                        break
                try:
                    if embeddings:
                        self._send("BGENI %d %d%s %s %s\n" % (slot, max_new, keys, embeddings, idstr))
                    else:
                        self._send("BGEN %d %d%s %s\n" % (slot, max_new, keys, idstr))
                    local_reused, stopped, last_tick = 0, False, time.time()
                    while True:
                        if cancel_ev is not None and cancel_ev.is_set() and not stopped:
                            stopped = True
                            self._send("STOP\n")
                        try:
                            line = self._q.get(timeout=0.5)
                        except queue.Empty:
                            if time.time() - last_tick >= 10.0:
                                last_tick = time.time()
                                yield None
                            continue
                        if line is None:
                            admitted = True
                            self.error = "engine exited (rc=%s)" % self._exit_code_str()
                            raise EngineDied(self.error)
                        t = line.split()
                        if not t:
                            continue
                        c = t[0]
                        if c == "T" and len(t) > 1:
                            if not stopped:
                                n_yield += 1
                                # Buffer first token(s) until BADM so self.lock is released before yielding
                                # to the caller (prevents holding the admission lock across consumer pauses).
                                first_tokens.append(int(t[1]))
                        elif c == "PP" and len(t) >= 3:
                            self.progress, self.progress_total = int(t[1]), int(t[2])
                            if len(t) > 3:
                                self.progress_ms = float(t[3])
                            if len(t) > 4:
                                self.prefill_tok_s_mean = float(t[4])
                            if time.time() - last_tick >= 10.0:
                                last_tick = time.time()
                                yield None
                        elif c == "RESUME" and len(t) > 1:
                            local_reused = int(t[1])
                            self.reused = local_reused
                        elif c == "DONE":
                            st.update(self._parse_done(t[1:], local_reused))
                        elif c == "BADM":
                            if len(t) > 1 and t[1] != str(slot):
                                continue                      # not ours (cannot happen under the admission lock)
                            admitted = True
                            continued = len(t) > 2 and t[2] == "1"
                            break
                        elif c == "ERR":
                            admitted = True
                            raise ValueError(" ".join(t[1:]) or "engine error")
                finally:
                    if not admitted:
                        self._abort_admission()
            if st["finish"] == "nonfinite":
                raise ValueError("engine produced non-finite logits")
            if not continued:
                for tid in first_tokens:
                    yield tid
                st["generated"] = st["generated"] or n_yield
            else:
                bstopped, bdone, last_tick = False, False, time.time()
                try:
                    for tid in first_tokens:
                        if cancel_ev is not None and cancel_ev.is_set() and not bstopped:
                            bstopped = True
                            self._send("BSTOP %d\n" % slot)
                            break
                        yield tid
                    while True:
                        if cancel_ev is not None and cancel_ev.is_set() and not bstopped:
                            bstopped = True
                            self._send("BSTOP %d\n" % slot)
                        try:
                            item = sq.get(timeout=0.5)
                        except queue.Empty:
                            if self.proc.poll() is not None:
                                bdone = True
                                raise EngineDied(self.error or "engine exited (rc=%s)" % self._exit_code_str())
                            if time.time() - last_tick >= 10.0:
                                last_tick = time.time()
                                yield None
                            continue
                        if item is None:
                            bdone = True
                            self.error = "engine exited (rc=%s)" % self._exit_code_str()
                            raise EngineDied(self.error)
                        last_tick = time.time()
                        if item[0] == "BT":
                            if not bstopped:
                                yield item[1]
                        elif item[0] == "BDONE":
                            bdone = True
                            st.update(generated=item[1], decode_ms=item[3], finish=item[2])
                            if item[2] == "nonfinite":
                                raise ValueError("engine produced non-finite logits")
                            break
                finally:
                    if not bdone:      # consumer aborted: stop + drain so the slot is clean before reuse
                        try:
                            if not bstopped:
                                self._send("BSTOP %d\n" % slot)
                            deadline = time.time() + 30.0
                            while time.time() < deadline:
                                try:
                                    item = sq.get(timeout=0.5)
                                except queue.Empty:
                                    if self.proc.poll() is not None:
                                        break
                                    continue
                                if item is None or item[0] == "BDONE":
                                    break
                        except EngineDied:
                            pass
        finally:
            if stats_out is not None:
                stats_out.clear()
                stats_out.update(st)
            self.last = dict(st)
            self._slot_pool.release(slot)

    def close(self):
        if self.proc is None:
            return
        try:
            if self.proc.poll() is None:
                try:
                    self._send("QUIT\n")
                    self.proc.wait(timeout=3)
                except Exception:
                    pass
            self._kill()
            self.proc.wait(timeout=5)
        except Exception:
            pass
        for f in (self.proc.stdin, self.proc.stdout):
            try:
                f.close()
            except Exception:
                pass

    def restart(self):
        self.close()
        self._start()


# Hidden backward-compat alias (pre-1.2.0 name).
StrataEngine = ArchitecEngine
