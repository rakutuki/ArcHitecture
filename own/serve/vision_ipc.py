# Origin: own (ArcHitecture)
"""ResidentVision: resident `architec-vision` child; image -> .sve embedding file via ENC/OK line protocol."""
import base64
import hashlib
import io
import os
import queue
import shutil
import subprocess
import tempfile
import threading
import time
import uuid
from collections import OrderedDict
from pathlib import Path

MAGIC = (b"\x89PNG\r\n\x1a\n", b"\xff\xd8\xff", b"BM", b"GIF87a", b"GIF89a")


def work_dir():
    """Create a temp dir whose path has no spaces (the vision exe parses a plain line protocol).

    Prefer %TEMP% first so ephemeral vis-* directories never pollute the server working directory
    (e.g. an immutable production folder).
    """
    cands = [Path(tempfile.gettempdir()), Path.cwd(), Path(os.environ.get("SystemDrive", "C:") + os.sep)]
    for base in cands:
        try:
            if " " in str(base):
                continue
            return Path(tempfile.mkdtemp(prefix="vis-", dir=str(base)))
        except OSError:
            continue
    return Path(tempfile.mkdtemp(prefix="vis-"))


def _scrub_unlink(path):
    """Overwrite file bytes with zeros before unlinking (confidential cleanup)."""
    p = Path(path)
    try:
        if p.is_file():
            sz = p.stat().st_size
            if sz > 0:
                z = b"\x00" * min(sz, 65536)
                with open(p, "r+b") as f:
                    rem = sz
                    while rem > 0:
                        n = min(rem, len(z))
                        f.write(z[:n])
                        rem -= n
                    f.flush()
    except OSError:
        pass
    try:
        p.unlink()
    except OSError:
        pass


def load_bytes(source):
    """data: URL / file:// URL / local path -> image bytes (PNG/JPEG/BMP/GIF; others converted via PIL if present)."""
    if source.startswith("data:"):
        head, _, payload = source.partition(",")
        raw = base64.b64decode(payload) if ";base64" in head else payload.encode("latin-1")
    else:
        p = source[7:] if source.lower().startswith("file://") else source
        if p.startswith("/") and len(p) > 2 and p[2] == ":":
            p = p[1:]                                # file:///C:/x -> C:/x
        if p.startswith("\\\\") or p.startswith("//"):
            raise ValueError("network image paths are not allowed")
        if source.lower().startswith(("http://", "https://")):
            raise ValueError("remote image URLs are not supported")
        try:
            raw = Path(p).read_bytes()
        except OSError as e:
            raise ValueError("cannot read image: %s" % e)
    if not raw:
        raise ValueError("empty image")
    if raw.startswith(MAGIC):
        return raw
    try:
        from PIL import Image
        buf = io.BytesIO()
        Image.open(io.BytesIO(raw)).convert("RGB").save(buf, "PNG")
        return buf.getvalue()
    except Exception:
        raise ValueError("unsupported image format")


class VisionUnavailableError(RuntimeError):
    """Vision encoder failed to start / timed out / died (HTTP 503). Bad images stay ValueError (HTTP 400)."""


class ResidentVision:
    def __init__(self, exe, mmproj, model, gpu=None, gpu_pci=None, threads=None, max_tokens=None, min_tokens=None,
                 extra_args=(), env=None, log=None, winjob=None, ready_timeout_s=600.0, cache_max=64,
                 async_ready=False, defer_until=None, encode_timeout=None, ephemeral=False):
        self.ephemeral = bool(ephemeral)
        if self.ephemeral:
            cache_max = 0
            log = None
        self.dir = None if (self.ephemeral and bool(async_ready)) else work_dir()
        if encode_timeout is None:
            encode_timeout = os.environ.get("ARCHI_VISION_TIMEOUT_S") or 60.0
        try:
            self.encode_timeout = float(encode_timeout)
        except (TypeError, ValueError):
            raise ValueError("vision encode timeout must be a number of seconds, not %r" % (encode_timeout,))
        if self.encode_timeout <= 0:
            raise ValueError("vision encode timeout must be > 0")
        self.cache_hits = self.cache_misses = self.timeouts = self.restarts = 0
        self._needs_restart = False
        self._inuse = {}                             # .sve name -> pin count (never evicted while a request still needs it)
        cmd = [str(x) for x in (exe if isinstance(exe, (list, tuple)) else [exe])] + ["--mmproj", str(mmproj)]
        if model:
            cmd += ["--model", str(model)]
        if gpu:
            cmd.append("--gpu")
            if gpu_pci:
                cmd += ["--gpu-pci", str(gpu_pci)]
        for flag, v in (("--threads", threads), ("--max-tokens", max_tokens), ("--min-tokens", min_tokens)):
            if v:
                cmd += [flag, str(v)]
        cmd += [str(a) for a in extra_args]
        self.cache = OrderedDict()
        self.cache_max = cache_max
        self.lock = threading.Lock()
        self.dead = None
        proc_env = None if env is None else {**os.environ, **{str(k): str(v) for k, v in env.items()}}
        self._async_ready = bool(async_ready)
        self._ready_timeout_s = ready_timeout_s
        self._ready_ev = threading.Event()
        self._kick_ev = threading.Event()
        self._state_lock = threading.Lock()
        self._closed = False
        self._started = False
        self._bg_thread = None
        self._cmd, self._proc_env, self._log, self._winjob = cmd, proc_env, log, winjob
        self.proc = None
        self._q = queue.Queue()
        if self._async_ready:
            self._bg_thread = threading.Thread(target=self._bg_start, args=(defer_until,), daemon=True)
            self._bg_thread.start()
            return
        self._launch()
        self._await_ready(ready_timeout_s)
        self._ready_ev.set()

    def _ensure_dir(self):
        if self.dir is None:
            self.dir = work_dir()
        return self.dir

    def _launch(self):
        wdir = self._ensure_dir()
        logf = open(self._log, "a", encoding="utf-8", errors="replace") if self._log else None
        try:
            cflags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if (os.name == "nt" and os.environ.get("ARCHI_NO_WINDOW") == "1") else 0
            self.proc = subprocess.Popen(self._cmd, cwd=str(wdir), env=self._proc_env, stdin=subprocess.PIPE,
                                         stdout=subprocess.PIPE, stderr=logf if logf else subprocess.DEVNULL,
                                         text=True, encoding="utf-8", errors="replace", bufsize=1, creationflags=cflags)
        finally:
            if logf:
                logf.close()
        if self._winjob:
            self._winjob.assign(self.proc)
        self._q = queue.Queue()                      # fresh queue per child: a killed child's leftovers cannot leak
        threading.Thread(target=self._reader, args=(self.proc, self._q), daemon=True).start()
        self._started = True

    def _bg_start(self, defer_until):
        try:
            if defer_until is not None:
                while not (defer_until.is_set() or self._kick_ev.is_set() or self._closed):
                    defer_until.wait(0.05)
            with self._state_lock:
                if self._closed:
                    if self.dead is None:
                        self.dead = "vision shut down"
                    return
                try:
                    self._launch()
                except Exception as e:
                    if self.dead is None:
                        self.dead = "vision launch failed: %s" % e
                    return
            self._await_ready(self._ready_timeout_s)
        except Exception as e:
            if self.dead is None:
                self.dead = str(e)
        finally:
            self._ready_ev.set()

    def ensure_ready(self, timeout=None):
        if not self._ready_ev.is_set():
            self._kick_ev.set()
            self._ready_ev.wait(timeout)
        if not self._ready_ev.is_set():
            raise VisionUnavailableError("vision encoder ready timeout")
        if not self.alive() and not self._needs_restart:
            raise VisionUnavailableError(self.dead or "vision encoder is not running")

    @staticmethod
    def _reader(proc, q):
        try:
            for line in proc.stdout:
                q.put(line.rstrip("\r\n"))
        except Exception:
            pass
        q.put(None)

    def _await_ready(self, timeout):
        end = time.time() + timeout
        while time.time() < end:
            try:
                line = self._q.get(timeout=0.5)
            except queue.Empty:
                continue
            if line is None:
                self.dead = "vision exited before READY"
                raise RuntimeError(self.dead)
            if line.startswith("READY"):
                return
        self.dead = "vision ready timeout"
        self.shutdown()
        raise RuntimeError(self.dead)

    def alive(self):
        if self.dead is not None or self._closed:
            return False
        if self.proc is None:
            return self._async_ready and not self._ready_ev.is_set()
        return self.proc.poll() is None

    def stats(self):
        size = len(self.cache)
        return {"ready": self._ready_ev.is_set() and self.dead is None and not self._closed, "alive": self.alive(),
                "dead": self.dead, "cache_hits": self.cache_hits, "cache_misses": self.cache_misses,
                "cache_size": size, "cache_max": self.cache_max, "timeouts": self.timeouts,
                "restarts": self.restarts, "restart_pending": self._needs_restart}

    def _kill_child(self):
        proc = self.proc
        if proc is None:
            return
        try:
            if proc.poll() is None:
                proc.kill()
            proc.wait(timeout=5)
        except Exception:
            pass
        for f in (proc.stdin, proc.stdout):
            try:
                f.close()
            except Exception:
                pass

    def _restart_locked(self):
        """Relaunch the child after a timeout (caller holds self.lock)."""
        try:
            self._launch()
            self._await_ready(self._ready_timeout_s)
        except Exception as e:
            if self.dead is None:
                self.dead = "vision restart failed: %s" % e
            raise VisionUnavailableError(self.dead)
        self._needs_restart = False
        self.restarts += 1

    def encode(self, source, keep=()):
        """Encode one image source -> (sve_path, n_tokens). SHA256-keyed LRU cache; names in `keep` are never evicted."""
        raw = load_bytes(source)
        key = hashlib.sha256(raw).hexdigest()[:32]
        with self.lock:
            hit = self.cache.get(key)
            if hit and hit[0].exists():
                self.cache.move_to_end(key)
                self.cache_hits += 1
                return hit
        self.ensure_ready(timeout=self._ready_timeout_s)
        with self.lock:
            hit = self.cache.get(key)
            if hit and hit[0].exists():
                self.cache.move_to_end(key)
                self.cache_hits += 1
                return hit
            if self._needs_restart:
                self._restart_locked()
            if not self.alive():
                raise VisionUnavailableError(self.dead or "vision encoder is not running")
            self.cache_misses += 1
            wdir = self._ensure_dir()
            img, sve = wdir / (key + ".img"), wdir / (key + ".sve")
            try:
                img.write_bytes(raw)
                self.proc.stdin.write("ENC %s %s\n" % (img.name, sve.name))
                self.proc.stdin.flush()
                deadline = time.time() + self.encode_timeout
                while True:
                    try:
                        line = self._q.get(timeout=max(0.01, deadline - time.time()))
                    except queue.Empty:
                        self.timeouts += 1
                        self._needs_restart = True
                        self._kill_child()
                        if self.ephemeral:
                            _scrub_unlink(sve)
                        else:
                            try:
                                sve.unlink()
                            except OSError:
                                pass
                        raise VisionUnavailableError("vision encode timed out")
                    if line is None:
                        self.dead = "vision exited"
                        raise VisionUnavailableError("vision encoder died")
                    t = line.split()
                    if t and t[0] == "OK":
                        n = int(t[1])
                        break
                    if t and t[0] == "ERR":
                        raise ValueError("vision: " + " ".join(t[1:]))
            finally:
                if self.ephemeral:
                    _scrub_unlink(img)
                else:
                    try:
                        img.unlink()
                    except OSError:
                        pass
            self.cache[key] = (sve, n)
            keep_names = {Path(k).name for k in keep}
            for k in list(self.cache):
                if len(self.cache) <= self.cache_max:
                    break
                if (self.cache[k][0].name not in keep_names and k != key
                        and not self._inuse.get(self.cache[k][0].name)):
                    p, _ = self.cache.pop(k)
                    if self.ephemeral:
                        _scrub_unlink(p)
                    else:
                        try:
                            p.unlink()
                        except OSError:
                            pass
            return sve, n

    def encode_all(self, sources):
        """Encode every source; the resulting .sve files are pinned against eviction until release(encoded)."""
        out = []
        try:
            for s in sources:
                out.append(self.encode(s, keep=[p for p, _ in out]))
                with self.lock:
                    n = out[-1][0].name
                    self._inuse[n] = self._inuse.get(n, 0) + 1
        except BaseException:
            self.release(out)
            raise
        return out

    def release(self, encoded):
        with self.lock:
            for p, _ in encoded or ():
                n = Path(p).name
                c = self._inuse.get(n, 0) - 1
                if c > 0:
                    self._inuse[n] = c
                else:
                    self._inuse.pop(n, None)
                    if self.ephemeral or self.cache_max <= 0:
                        for k in [ck for ck, (cp, _) in self.cache.items() if cp.name == n]:
                            cp, _ = self.cache.pop(k)
                            if self.ephemeral:
                                _scrub_unlink(cp)
                            else:
                                try:
                                    cp.unlink()
                                except OSError:
                                    pass

    def combine_embeddings(self, encoded):
        """One image -> its cached .sve; several -> a concatenated temp .sve (caller deletes it in `finally`)."""
        if len(encoded) == 1:
            return encoded[0][0]
        out = self._ensure_dir() / ("comb-%s.sve" % uuid.uuid4().hex[:12])
        with open(out, "wb") as f:
            for p, _ in encoded:
                f.write(Path(p).read_bytes())
        return out

    def shutdown(self):
        with self._state_lock:
            self._closed = True
            self._kick_ev.set()
            proc = self.proc
        if proc is not None:
            try:
                if proc.poll() is None:
                    try:
                        proc.stdin.write("QUIT\n")
                        proc.stdin.flush()
                        proc.wait(timeout=3)
                    except Exception:
                        pass
                    if proc.poll() is None:
                        proc.kill()
                        proc.wait(timeout=5)
            except Exception:
                pass
            for f in (proc.stdin, proc.stdout):
                try:
                    f.close()
                except Exception:
                    pass
        if self.dir is not None:
            if self.ephemeral and self.dir.exists():
                try:
                    for child in list(self.dir.iterdir()):
                        _scrub_unlink(child)
                except OSError:
                    pass
            shutil.rmtree(self.dir, ignore_errors=True)
        t = self._bg_thread
        if t is not None and t.is_alive() and t is not threading.current_thread():
            t.join(2.0)
