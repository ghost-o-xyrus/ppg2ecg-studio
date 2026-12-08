"""The automatic checks a new model must pass before it is added (setup.py --add-model).

    python -m studio.engine.checks MODEL_ID          (prints one JSON list; run by setup.py in its own process)

| Check          | Requirement                                                          | If it fails            |
|----------------|----------------------------------------------------------------------|------------------------|
| Interface      | float32 windows [N, L] at its rate and window in, the same shape out, | refused                |
|                | all values finite                                                     |                        |
| Rate, window   | native rate 25-500 Hz, window 1-30 s                                  | refused                |
| Determinism    | same input twice -> same output, or declared stochastic with a seed   | refused                |
| Speed          | real-time factor <= 1.0 on this computer (warning above 0.5)          | refused above 1.0      |
| Load, memory   | loads in <= 20 s using <= 3 GB                                        | warning; refused above |
|                |                                                                       | 60 s or 6 GB           |
| Sanity         | on a built-in 30-s synthetic PPG, R peaks on at least half the beats  | warning only           |
| Paperwork      | citation and licence filled in                                        | refused                |
| Behaviour      | no network access and no file writes outside its own folders while    | refused                |
|                | running                                                               |                        |

The behaviour check uses a Python audit hook, which cannot be removed again: that is why the checks run in a
process of their own.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

OK, WARN, REFUSE = "ok", "warning", "refused"
RUNTIMES = ("numpy", "onnx", "torch", "tensorflow")


def _row(name, requirement, verdict, detail):
    return {"check": name, "requirement": requirement, "verdict": verdict, "detail": detail}


def manifest_checks(spec) -> list[dict]:
    """Checks that need only the manifest (also run by setup.py before anything is installed)."""
    rows = []
    ok = 25 <= spec.native_fs <= 500 and 1 <= spec.window_s <= 30
    rows.append(_row("Rate and window", "native rate 25-500 Hz, window 1-30 s", OK if ok else REFUSE,
                     f"{spec.native_fs:g} Hz, {spec.window_s:g} s"))
    missing = [k for k in ("citation", "licence") if not str(getattr(spec, k, "")).strip()]
    rows.append(_row("Paperwork", "citation and licence filled in", REFUSE if missing else OK,
                     "missing: " + ", ".join(missing) if missing else "citation and licence given"))
    if spec.runtime not in RUNTIMES:
        rows.append(_row("Runtime", "one of " + ", ".join(RUNTIMES), REFUSE, spec.runtime))
    return rows


def _peak_mb():
    """Peak working set of this process (MB); None where it cannot be read."""
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        class PMC(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                        ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]
        c = PMC()
        c.cb = ctypes.sizeof(PMC)
        h = ctypes.windll.kernel32.GetCurrentProcess()
        if ctypes.windll.psapi.GetProcessMemoryInfo(h, ctypes.byref(c), c.cb):
            return c.PeakWorkingSetSize / 2 ** 20
        return None
    try:
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    except Exception:  # noqa: BLE001
        return None


class _Watch:
    """Audit hook: records network access and file writes outside the allowed folders while active."""

    def __init__(self, allowed):
        import tempfile
        self.allowed = [str(Path(a).resolve()).lower() for a in allowed] + \
            [str(Path(tempfile.gettempdir()).resolve()).lower()]
        self.on = False
        self.events = []
        sys.addaudithook(self._hook)

    def _hook(self, event, args):
        if not self.on:
            return
        if event in ("socket.connect", "socket.getaddrinfo", "socket.sendto", "urllib.Request"):
            self.events.append(f"network: {event} {str(args[:2])[:80]}")
        elif event == "open" and len(args) >= 2 and args[0] is not None:
            mode = args[1] if isinstance(args[1], str) else ""
            flags = args[2] if len(args) > 2 and isinstance(args[2], int) else 0
            writes = any(c in mode for c in "wax+") or bool(flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT))
            if writes and isinstance(args[0], (str, bytes, os.PathLike)):
                p = os.fsdecode(args[0])
                try:
                    p = str(Path(p).resolve()).lower()
                except OSError:
                    p = p.lower()
                if not any(p.startswith(a) for a in self.allowed):
                    self.events.append(f"file write: {p}")


def run_checks(model_id: str) -> list[dict]:
    import numpy as np

    from .. import config
    from . import discover, load_model, run_model
    from .registry import READY
    spec = {s.id: s for s in discover()}.get(model_id)
    if spec is None:
        return [_row("Manifest", "models/<id>/model.yaml readable", REFUSE, f"no model '{model_id}'")]
    rows = manifest_checks(spec)
    import bench.models.base  # noqa: F401  (shared code: its import time is not the model's load time)
    import bench.runner  # noqa: F401
    import scipy.signal  # noqa: F401
    watch = _Watch([spec.folder, spec.weights_dir])
    base = _peak_mb() or 0.0
    t = time.perf_counter()
    lm = load_model(spec, "cpu")
    load_s = time.perf_counter() - t
    mem = (_peak_mb() or base) - base
    if lm.status != READY:
        rows.append(_row("Load and memory", "loads in <= 20 s using <= 3 GB", REFUSE, lm.error[:200]))
        return rows
    v = OK if load_s <= 20 and mem <= 3072 else WARN if load_s <= 60 and mem <= 6144 else REFUSE
    rows.append(_row("Load and memory", "loads in <= 20 s using <= 3 GB (refused above 60 s or 6 GB)", v,
                     f"{load_s:.1f} s, {mem:.0f} MB"))
    ad = lm.adapter
    g = np.random.default_rng(0)
    L = int(ad.window_len)
    w = np.clip(g.normal(0, 0.5, (3, L)), -1, 1).astype(np.float32)
    watch.on = True
    try:
        try:
            y1 = np.asarray(ad.infer(w))
            good = y1.shape == w.shape and bool(np.isfinite(y1).all())
            detail = f"in {w.shape}, out {y1.shape}" + ("" if np.isfinite(y1).all() else ", non-finite values")
        except Exception as e:  # noqa: BLE001
            y1, good, detail = None, False, f"{type(e).__name__}: {e}"[:200]
        rows.append(_row("Interface", "float32 windows [N, L] in, the same shape out, all finite",
                         OK if good else REFUSE, detail))
        if y1 is not None:
            if hasattr(ad, "seed"):
                ad.seed = 0
            y2 = np.asarray(ad.infer(w))
            same = y2.shape == y1.shape and np.allclose(y1, y2, atol=1e-6, equal_nan=True)
            if same:
                v, d = OK, "same input, same output"
            elif spec.stochastic and hasattr(ad, "seed"):
                ad.seed = 0
                y3 = np.asarray(ad.infer(w))
                ad.seed = 0
                y4 = np.asarray(ad.infer(w))
                v = OK if np.allclose(y3, y4, atol=1e-6) else REFUSE
                d = "stochastic; the same seed gives the same output" if v == OK else \
                    "stochastic, but the same seed gives different outputs"
            else:
                v, d = REFUSE, "outputs differ and the model is not declared stochastic with a seed"
            rows.append(_row("Determinism", "same input twice gives the same output, or stochastic with a seed",
                             v, d))
        from bench import dsp
        from bench.datasets import make_synthetic
        r = make_synthetic(subject="check", duration=30.0, fs=128.0, hr=72.0, seed=3)
        ppg = dsp.resample(r.ppg, r.ppg_fs, config.WORK_FS)
        peaks = dsp.detect_ppg_peaks(ppg, config.WORK_FS)
        try:
            res = run_model(lm, ppg, peaks)
            rt = res.rt_factor
            rows.append(_row("Speed", "real-time factor <= 1.0 (warning above 0.5)",
                             OK if rt <= 0.5 else WARN if rt <= 1.0 else REFUSE,
                             f"10 s of PPG in {rt * 10:.2f} s"))
            beats, pulses = res.vs_ppg.get("beats", 0), res.vs_ppg.get("pulses", 0)
            rows.append(_row("Sanity", "R peaks on at least half the beats of a 30-s synthetic PPG",
                             OK if pulses and beats >= 0.5 * pulses else WARN, f"{beats} R peaks for {pulses} pulses"))
        except Exception as e:  # noqa: BLE001
            rows.append(_row("Speed", "real-time factor <= 1.0", REFUSE, f"{type(e).__name__}: {e}"[:200]))
    finally:
        watch.on = False
    ev = sorted(set(watch.events))
    rows.append(_row("Behaviour", "no network access and no file writes outside its own folders while running",
                     REFUSE if ev else OK, "; ".join(ev[:3]) if ev else "none seen"))
    return rows


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    rows = run_checks(argv[0])
    sys.stdout.write("\nCHECKS-JSON " + json.dumps(rows) + "\n")
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
