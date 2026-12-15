# Origin: own (ArcHitecture)
"""WinJob: Windows Job Object (KILL_ON_JOB_CLOSE) so child engines never outlive this process. No-op elsewhere."""
import os
import sys
import threading

JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x2000
JobObjectExtendedLimitInformation = 9
PROCESS_SET_QUOTA = 0x0100
PROCESS_TERMINATE = 0x0001
ENABLE_QUICK_EDIT_MODE = 0x0040
ENABLE_EXTENDED_FLAGS = 0x0080
STD_INPUT_HANDLE = -10


def disable_console_quick_edit(k32=None) -> bool:
    """Turns QuickEdit off on the console input (a click into the window would freeze stdout and the engine).
    Safe no-op (False) off Windows, without a console (pipe/file) or on any error.  `k32` is injectable for tests."""
    try:
        if k32 is None:
            if os.name != "nt":
                return False
            import ctypes
            k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        import ctypes
        h = k32.GetStdHandle(STD_INPUT_HANDLE)
        if not h or h == ctypes.c_void_p(-1).value:
            return False
        mode = ctypes.c_uint32(0)
        if not k32.GetConsoleMode(h, ctypes.byref(mode)):
            return False
        new_mode = (mode.value & ~ENABLE_QUICK_EDIT_MODE) | ENABLE_EXTENDED_FLAGS
        return bool(k32.SetConsoleMode(h, new_mode))
    except Exception:
        return False


class WinJob:
    def __init__(self):
        self.handle = None
        self.active = False
        if os.name != "nt":
            return
        try:
            import ctypes
            from ctypes import wintypes
            self._ct, self._wt = ctypes, wintypes
            k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            k32.CreateJobObjectW.restype = wintypes.HANDLE
            k32.CreateJobObjectW.argtypes = [wintypes.LPVOID, wintypes.LPCWSTR]
            k32.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, wintypes.LPVOID, wintypes.DWORD]
            k32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
            k32.OpenProcess.restype = wintypes.HANDLE
            k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
            k32.CloseHandle.argtypes = [wintypes.HANDLE]
            self._k32 = k32
            h = k32.CreateJobObjectW(None, None)
            if not h:
                return
            size_t = ctypes.c_size_t

            class BASIC(ctypes.Structure):
                _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64), ("PerJobUserTimeLimit", ctypes.c_int64),
                            ("LimitFlags", wintypes.DWORD), ("MinimumWorkingSetSize", size_t),
                            ("MaximumWorkingSetSize", size_t), ("ActiveProcessLimit", wintypes.DWORD),
                            ("Affinity", ctypes.c_void_p), ("PriorityClass", wintypes.DWORD),
                            ("SchedulingClass", wintypes.DWORD)]

            class IO(ctypes.Structure):
                _fields_ = [(n, ctypes.c_uint64) for n in ("a", "b", "c", "d", "e", "f")]

            class EXT(ctypes.Structure):
                _fields_ = [("Basic", BASIC), ("Io", IO), ("ProcessMemoryLimit", size_t),
                            ("JobMemoryLimit", size_t), ("PeakProcessMemoryUsed", size_t), ("PeakJobMemoryUsed", size_t)]

            info = EXT()
            info.Basic.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
            if not k32.SetInformationJobObject(h, JobObjectExtendedLimitInformation, ctypes.byref(info), ctypes.sizeof(info)):
                k32.CloseHandle(h)
                return
            self.handle, self.active = h, True
        except Exception:
            self.handle, self.active = None, False

    def assign(self, pid_or_popen):
        """Attach a process (Popen or pid) to the job. Returns True on success; False/no-op when inactive."""
        if not self.active or self.handle is None:
            return False
        try:
            if hasattr(pid_or_popen, "_handle") and pid_or_popen._handle:
                ph, own = int(pid_or_popen._handle), False
            else:
                pid = pid_or_popen.pid if hasattr(pid_or_popen, "pid") else int(pid_or_popen)
                ph, own = self._k32.OpenProcess(PROCESS_SET_QUOTA | PROCESS_TERMINATE, False, pid), True
                if not ph:
                    return False
            ok = bool(self._k32.AssignProcessToJobObject(self.handle, self._wt.HANDLE(ph)))
            if own:
                self._k32.CloseHandle(self._wt.HANDLE(ph))
            return ok
        except Exception:
            return False

    def close(self):
        h, self.handle, self.active = self.handle, None, False
        if h is not None:
            try:
                self._k32.CloseHandle(h)
            except Exception:
                pass

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()


ES_CONTINUOUS = 0x80000000
ES_SYSTEM_REQUIRED = 0x00000001


def _set_thread_execution_state_fn():
    import ctypes
    fn = ctypes.windll.kernel32.SetThreadExecutionState
    fn.argtypes = [ctypes.c_uint32]
    fn.restype = ctypes.c_uint32
    return fn


class KeepAwake:
    """Windows sleep inhibitor while requests are active/queued (reference-counted on one worker thread)."""

    def __init__(self, call=None):
        self._call = call
        self._count = 0
        self._cond = threading.Condition()
        self._closed = False
        self._thread = None

    @classmethod
    def create(cls, enabled: bool, say=print):
        if not enabled:
            return None
        if not sys.platform.startswith("win"):
            say('[architec] "prevent_sleep" is Windows-only: ignored here', flush=True)
            return None
        try:
            ka = cls(_set_thread_execution_state_fn())
        except (ImportError, AttributeError, OSError) as e:
            say(f'[architec] "prevent_sleep" could not be initialized: {e}', flush=True)
            return None
        import atexit
        atexit.register(ka.close)
        say("[architec] prevent_sleep: keeping Windows awake while a request runs", flush=True)
        return ka

    def _loop(self):
        held = False
        while True:
            with self._cond:
                while not self._closed and (self._count > 0) == held:
                    self._cond.wait()
                if self._closed:
                    break
                want = self._count > 0
            try:
                self._call(ES_CONTINUOUS | ES_SYSTEM_REQUIRED if want else ES_CONTINUOUS)
            except Exception:
                pass
            held = want
        try:
            self._call(ES_CONTINUOUS)
        except Exception:
            pass

    def acquire(self):
        with self._cond:
            if self._closed:
                return
            self._count += 1
            if self._thread is None:
                import threading as _t
                self._thread = _t.Thread(target=self._loop, daemon=True, name="own-keepawake")
                self._thread.start()
            self._cond.notify_all()

    def release(self):
        with self._cond:
            self._count = max(0, self._count - 1)
            self._cond.notify_all()

    def close(self):
        with self._cond:
            self._closed = True
            self._cond.notify_all()
        t = self._thread
        if t is not None:
            import threading as _t
            if t is not _t.current_thread():
                t.join(timeout=2)
