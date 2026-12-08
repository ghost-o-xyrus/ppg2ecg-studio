"""The engine process: models load and run outside the window's process.

Two ways to run it:
  * child (default): the window spawns `serve` in a separate Python process connected by a pipe; it ends with
    the window.
  * resident ("Keep models ready"): `python -m studio.engine.resident` keeps running in the system tray after the
    window closes and listens on a named pipe; every later window connects to it, so the models are ready at once.

Either way the engine loads every model on parallel threads and reports each one as it is ready (status dots go
green one by one); a ready model can run while others are still loading. Runs (and large-file jobs) are queued
and executed one at a time. If the engine dies (a model crashed it), pending runs fail with EngineCrashed, the
engine is started again and the models reload; the window keeps running.

Messages (tuples) window -> engine:  ("load", specs, device) | ("run", job, model_id, args)
                                     ("large", job, model_ids, kwargs) | ("cancel", job) | ("quit",) | ("stop",)
                  engine -> window:  ("status", ModelState) | ("result", job, value) | ("error", job, text)
                                     ("progress", job, model_id, done_s, total_s)
"""
from __future__ import annotations

import hashlib
import multiprocessing as mp
import os
import secrets
import subprocess
import sys
import threading
import time
import traceback
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field

from .. import config

LOAD_THREADS = 4


@dataclass
class ModelState:
    """What the window knows about a model in the engine (the same fields as registry.LoadedModel)."""
    spec: object
    status: str
    error: str = ""
    device: str = "CPU"
    load_seconds: float = 0.0
    info: dict = field(default_factory=dict)


class EngineCrashed(RuntimeError):
    pass


# ---------------------------------------------------------------- resident engine address
def address() -> str:
    """Named pipe of the resident engine, one per installation folder and user (PPG2ECG_ENGINE_PIPE overrides it,
    for the tests)."""
    if os.environ.get("PPG2ECG_ENGINE_PIPE"):
        return os.environ["PPG2ECG_ENGINE_PIPE"]
    tag = hashlib.sha1(f"{config.ROOT}|{os.environ.get('USERNAME', '')}".encode()).hexdigest()[:12]
    return rf"\\.\pipe\ppg2ecg-studio-engine-{tag}" if sys.platform == "win32" else \
        str(config.user_dir() / f"engine-{tag}.sock")


def authkey() -> bytes:
    """Shared secret between the window and the resident engine, kept in the user's settings folder."""
    f = config.user_dir() / "engine.key"
    try:
        k = f.read_bytes()
        if len(k) >= 16:
            return k
    except OSError:
        pass
    k = secrets.token_bytes(32)
    try:
        f.write_bytes(k)
    except OSError:
        pass
    return k


# ---------------------------------------------------------------- engine side
class Server:
    """The models of one engine process and the work queue; serves one window connection at a time."""

    def __init__(self, on_change=None):
        os.environ.setdefault("TQDM_DISABLE", "1")
        self.models = {}
        self.loading = set()
        self.loader = ThreadPoolExecutor(LOAD_THREADS, thread_name_prefix="load")
        self.runner = ThreadPoolExecutor(1, thread_name_prefix="run")
        self.cancel = {}                         # job -> threading.Event
        self.conn = None
        self.send_lock = threading.Lock()
        self.on_change = on_change or (lambda: None)

    def send(self, msg):
        with self.send_lock:
            c = self.conn
            if c is None:
                return
            try:
                c.send(msg)
            except (OSError, EOFError, BrokenPipeError):
                pass

    def _state(self, lm):
        return ModelState(lm.spec, lm.status, lm.error, lm.info.get("device", lm.device), lm.load_seconds,
                          dict(lm.info))

    def _load_one(self, spec, device):
        from . import load_model
        lm = load_model(spec, device)
        self.models[spec.id] = lm
        self.loading.discard(spec.id)
        self.send(("status", self._state(lm)))
        self.on_change()

    def load(self, specs, device):
        from .registry import LOADING
        # fast models first, so the template and Zhu DCT are ready at once
        for s in sorted(specs, key=lambda s: (s.runtime != "numpy", s.runtime == "torch", s.order)):
            lm = self.models.get(s.id)
            if lm is not None and lm.spec.version == s.version:      # resident: already in memory
                self.send(("status", self._state(lm)))
                continue
            self.send(("status", ModelState(s, LOADING)))
            if s.id not in self.loading:
                self.loading.add(s.id)
                self.loader.submit(self._load_one, s, device)

    def _run_one(self, job, model_id, args):
        from . import run_model
        from .registry import READY
        try:
            lm = self.models.get(model_id)
            if lm is None or lm.status != READY:
                raise RuntimeError(f"{model_id} is not ready")
            self.send(("result", job, run_model(lm, *args)))
        except Exception as e:  # noqa: BLE001 - reported to the window, the engine keeps going
            traceback.print_exc()
            self.send(("error", job, f"{type(e).__name__}: {e}"))

    def _large_one(self, job, ids, kw):
        from .. import large
        from .registry import READY
        ev = self.cancel.setdefault(job, threading.Event())
        try:
            models = [self.models[i] for i in ids if i in self.models and self.models[i].status == READY]
            if not models:
                raise RuntimeError("none of the selected models is ready")
            res = large.run_large(models, **kw, cancelled=ev.is_set,
                                  progress=lambda m, d, t: self.send(("progress", job, m, d, t)))
            self.send(("result", job, res))
        except large.Cancelled:
            self.send(("error", job, "cancelled"))
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            self.send(("error", job, f"{type(e).__name__}: {e}"))
        finally:
            self.cancel.pop(job, None)

    def handle(self, conn) -> str:
        """Serve one connection until it ends: 'quit' (the window asked the engine to end), 'stop' (stop a
        resident engine) or 'gone' (the window disappeared)."""
        self.conn = conn
        try:
            while True:
                try:
                    msg = conn.recv()
                except (EOFError, OSError):
                    return "gone"
                kind = msg[0]
                if kind == "load":
                    self.load(msg[1], msg[2])
                elif kind == "run":
                    self.runner.submit(self._run_one, *msg[1:])
                elif kind == "large":
                    self.cancel[msg[1]] = threading.Event()
                    self.runner.submit(self._large_one, *msg[1:])
                elif kind == "cancel":
                    ev = self.cancel.get(msg[1])
                    if ev is not None:
                        ev.set()
                elif kind == "_crash":                  # tests only: simulate a model taking the process down
                    os._exit(3)
                elif kind in ("quit", "stop"):
                    return kind
        finally:
            for ev in self.cancel.values():             # the window is gone: its large-file job stops too
                ev.set()
            with self.send_lock:
                self.conn = None

    def ready_count(self):
        from .registry import READY
        return sum(m.status == READY for m in self.models.values())


def serve(conn):
    """Child engine: one connection; the process ends with it."""
    Server().handle(conn)
    os._exit(0)                                         # do not wait for model threads


# ---------------------------------------------------------------- window side
def _python_w():
    exe = sys.executable
    if sys.platform == "win32" and exe.lower().endswith("python.exe"):
        w = exe[:-10] + "pythonw.exe"
        if os.path.exists(w):
            return w
    return exe


def start_resident():
    """Start the resident engine in its own process (it outlives the window)."""
    flags = 0
    if sys.platform == "win32":
        flags = subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP
    subprocess.Popen([_python_w(), "-m", "studio.engine.resident"], cwd=str(config.ROOT), creationflags=flags,
                     stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                     close_fds=True)


def connect_resident(timeout=0.0):
    """-> a Connection to the resident engine, or None. With a timeout, keeps trying (while it starts)."""
    from multiprocessing.connection import Client
    t = time.time()
    while True:
        try:
            return Client(address(), authkey=authkey())
        except (OSError, EOFError, mp.AuthenticationError):
            if time.time() - t >= timeout:
                return None
            time.sleep(0.25)


def stop_resident():
    c = connect_resident()
    if c is not None:
        try:
            c.send(("stop",))
        finally:
            c.close()
        return True
    return False


class Engine:
    """Client used by the window. on_status(ModelState) is called from a background thread.
    resident=True connects to the resident engine (starting it when it is not running)."""

    def __init__(self, on_status=None, on_restart=None, resident=False):
        self.on_status = on_status or (lambda st: None)
        self.on_restart = on_restart or (lambda: None)
        self.resident = bool(resident)
        self._jobs: dict[int, Future] = {}
        self._progress: dict[int, object] = {}
        self._next = 0
        self._lock = threading.Lock()
        self._specs, self._device = [], "auto"
        self._closing = False
        self._proc = None
        self.restarts = 0
        self.connected_to_running = False       # resident engine was already running (models ready at once)
        self._start()

    def _start(self):
        if self.resident:
            conn = connect_resident()
            self.connected_to_running = conn is not None
            if conn is None:
                start_resident()
                conn = connect_resident(timeout=60.0)
            if conn is None:                   # could not start it: fall back to a child engine
                self.resident = False
            else:
                self._conn = conn
        if not self.resident:
            ctx = mp.get_context("spawn")
            self._conn, child = ctx.Pipe()
            self._proc = ctx.Process(target=serve, args=(child,), name="ppg2ecg-engine", daemon=True)
            self._proc.start()
            child.close()
        self._reader = threading.Thread(target=self._read, name="engine-reader", daemon=True)
        self._reader.start()

    def _send(self, msg):
        with self._lock:
            self._conn.send(msg)

    def load(self, specs, device="auto"):
        self._specs, self._device = list(specs), device
        self._send(("load", self._specs, device))

    def _submit(self, msg_fn) -> tuple[int, Future]:
        f = Future()
        with self._lock:
            self._next += 1
            job = self._next
            self._jobs[job] = f
            try:
                self._conn.send(msg_fn(job))
            except (OSError, EOFError, BrokenPipeError) as e:
                self._jobs.pop(job, None)
                f.set_exception(EngineCrashed(f"engine not reachable: {e}"))
        return job, f

    def run(self, model_id, ppg128, peaks, ecg128=None, seed=0, src=None, segments=None) -> Future:
        return self._submit(lambda job: ("run", job, model_id, (ppg128, peaks, ecg128, seed, src, segments)))[1]

    def run_large(self, model_ids, on_progress=None, **kw) -> tuple[int, Future]:
        """Large-file job (studio.large.run_large keyword arguments). on_progress(model_id, done_s, total_s)."""
        job, f = self._submit(lambda job: ("large", job, list(model_ids), kw))
        if on_progress:
            self._progress[job] = on_progress
        return job, f

    def cancel(self, job):
        try:
            self._send(("cancel", job))
        except (OSError, EOFError, BrokenPipeError):
            pass

    def _read(self):
        conn = self._conn
        while True:
            try:
                msg = conn.recv()
            except (EOFError, OSError):
                break
            kind = msg[0]
            if kind == "status":
                self.on_status(msg[1])
            elif kind == "progress":
                cb = self._progress.get(msg[1])
                if cb:
                    cb(*msg[2:])
            elif kind in ("result", "error"):
                with self._lock:
                    f = self._jobs.pop(msg[1], None)
                self._progress.pop(msg[1], None)
                if f is not None:
                    f.set_result(msg[2]) if kind == "result" else f.set_exception(RuntimeError(msg[2]))
        if self._closing or conn is not self._conn:
            return
        self._crashed()

    def _crashed(self):
        code = self._proc.exitcode if self._proc is not None else None
        with self._lock:
            jobs, self._jobs = self._jobs, {}
        self._progress.clear()
        for f in jobs.values():
            f.set_exception(EngineCrashed(f"the engine stopped (exit code {code}); it was restarted"))
        self.restarts += 1
        self.on_restart()
        time.sleep(0.2)
        self._start()
        if self._specs:
            self.load(self._specs, self._device)

    def crash_for_test(self):
        self._send(("_crash",))

    def close(self, stop=False):
        """Child engine: ends it. Resident engine: disconnects and leaves it running (stop=True ends it)."""
        self._closing = True
        try:
            self._send(("stop",) if stop else ("quit",))
        except (OSError, EOFError, BrokenPipeError):
            pass
        if self._proc is not None:
            self._proc.join(3)
            if self._proc.is_alive():
                self._proc.kill()
        else:
            try:
                self._conn.close()
            except OSError:
                pass
