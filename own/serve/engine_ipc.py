# Origin: own (ArcHitecture)
# SPDX-License-Identifier: MIT
"""ArchitecEngine: line-protocol IPC to a resident `architec --serve` child (INFO/READY/GEN/GENI/PP/T/DONE/STOP)."""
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
        self._start()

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

    @staticmethod
    def _reader(proc, q):
        try:
            for line in proc.stdout:
                q.put(line.rstrip("\r\n"))
        except Exception:
            pass
        q.put(None)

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
                self.error = "engine exited before READY (rc=%s)" % proc.poll()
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

    def alive(self):
        return bool(self.proc and self.proc.poll() is None)

    def _send(self, line):
        try:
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
                    self.error = "engine exited (rc=%s)" % self.proc.poll()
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
                    self.error = "engine exited (rc=%s)" % self.proc.poll()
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
