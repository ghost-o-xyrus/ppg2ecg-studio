"""Large-file mode, the resident engine and the checks for new models (version 0.4)."""
import os
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path

import numpy as np
import pytest

from studio import config, engine, large

ROOT = Path(__file__).resolve().parents[1]


def _long_ppg(minutes=12.0, fs=125.0, seed=5):
    from bench.datasets import make_synthetic
    r = make_synthetic(subject="long", duration=minutes * 60, fs=fs, hr=70.0, seed=seed)
    return np.asarray(r.ppg, float), np.asarray(r.ecg, float), fs


# ---------------------------------------------------------------- large-file mode
def test_chunks_cover_the_file_and_join_a_short_tail():
    ch = large.chunks(60001, 125.0, 120)
    assert ch[0] == (0, 15000) and ch[-1] == (45000, 60001) and len(ch) == 4
    assert all(a == b for (_, a), (b, _) in zip(ch, ch[1:]))
    assert large.chunks(1000, 125.0, 120) == [(0, 1000)]


def test_estimate_uses_the_measured_speed():
    speed = {"a": {"rt_factor": 0.01}, "b": {"rt_factor": 0.1}}
    assert large.estimate_s(3600, ["a", "b"], speed) == pytest.approx(396)
    assert large.estimate_s(3600, ["a"], speed) < large.estimate_s(3600, ["a", "b"], speed)   # untick -> shorter
    assert large.estimate_s(100, ["unknown"], {}) == pytest.approx(100 * large.UNKNOWN_RT)


@pytest.mark.parametrize("fmt", ["csv", "npy", "npz"])
def test_whole_file_in_chunks_equals_one_run(tmp_path, fmt):
    """Chunks overlapping by one model window give the same reconstruction as one whole-file run."""
    from bench import dsp
    x, e, fs = _long_ppg(12)
    lm = engine.load_model(next(s for s in engine.discover() if s.id == "template"))
    seen = []
    files, sums = large.run_large([lm], x, fs, e, fs, out_dir=tmp_path, prefix="p", fmt=fmt, chunk_s=180,
                                  source_name="long.csv", progress=lambda m, d, t: seen.append(d / t))
    assert [f.name for f in files] == [f"p_ecg_template.{fmt}", "p_measurements.txt"]
    assert not list(tmp_path.glob("*.part")) and seen[-1] == pytest.approx(1.0) and len(seen) == 4
    if fmt == "csv":
        y = np.loadtxt(files[0], delimiter=",", skiprows=2)[:, 1]
    elif fmt == "npy":
        y = np.load(files[0])
    else:
        with np.load(files[0]) as z:
            y, f_out = z["ecg"], float(z["fs"])
        assert f_out == fs
    x128 = dsp.resample(x, fs, config.WORK_FS)
    whole, *_ = engine.reconstruct(lm, x128, src=(x, fs))
    w = dsp.resample(whole, config.WORK_FS, fs)
    n = min(len(w), len(y))
    assert len(y) == len(x)
    assert np.corrcoef(w[:n], y[:n])[0, 1] > 0.999
    s = sums[0]
    assert s.vs_true is not None and s.vs_true["r_f1_dc"] > 0.95 and s.vs_ppg["beats"] > 700
    txt = files[-1].read_text(encoding="utf-8")
    assert "large-file mode" in txt and "length-weighted mean" in txt and "Template baseline" in txt


def test_cancel_deletes_the_partial_files(tmp_path):
    x, _, fs = _long_ppg(8)
    lm = engine.load_model(next(s for s in engine.discover() if s.id == "template"))
    calls = []
    with pytest.raises(large.Cancelled):
        large.run_large([lm], x, fs, out_dir=tmp_path, prefix="c", chunk_s=120,
                        progress=lambda *a: calls.append(a), cancelled=lambda: len(calls) >= 2)
    assert not list(tmp_path.iterdir())


def test_large_job_through_the_engine_process(tmp_path):
    from studio.engine.process import Engine
    x, _, fs = _long_ppg(6)
    states, prog = {}, []
    eng = Engine(lambda st: states.__setitem__(st.spec.id, st))
    try:
        eng.load([s for s in engine.discover() if s.id == "template"], "cpu")
        t = time.time()
        while states.get("template") is None or states["template"].status == engine.LOADING:
            assert time.time() - t < 120
            time.sleep(0.05)
        job, fut = eng.run_large(["template"], on_progress=lambda *a: prog.append(a), x=x, fs=fs, out_dir=tmp_path,
                                 prefix="e", fmt="npy", chunk_s=120)
        files, sums = fut.result(300)
        assert np.load(files[0]).shape == (len(x),) and prog and prog[-1][1] == pytest.approx(prog[-1][2])
        job, fut = eng.run_large(["template"], x=x, fs=fs, out_dir=tmp_path / "b", prefix="e", chunk_s=60)
        eng.cancel(job)                                         # aborted at once
        with pytest.raises(RuntimeError, match="cancelled"):
            fut.result(300)
        assert not list((tmp_path / "b").glob("*"))
    finally:
        eng.close()


# ---------------------------------------------------------------- resident engine
def test_resident_engine_outlives_the_window(monkeypatch):
    from studio.engine import process
    monkeypatch.setenv("PPG2ECG_ENGINE_PIPE", rf"\\.\pipe\ppg2ecg-test-{uuid.uuid4().hex[:8]}" if os.name == "nt"
                       else str(Path("/tmp") / f"ppg2ecg-test-{uuid.uuid4().hex[:8]}"))
    specs = [s for s in engine.discover() if s.id in ("template", "zhu_dct")]

    def connect():
        states = {}
        ev = threading.Event()

        def on(st):
            states[st.spec.id] = st
            if all(i in states and states[i].status != engine.LOADING for i in ("template",)):
                ev.set()
        e = process.Engine(on, resident=True)
        e.load(specs, "cpu")
        assert ev.wait(120)
        return e, states

    e1, _ = connect()
    try:
        assert e1.resident and not e1.connected_to_running
        x = np.sin(2 * np.pi * 1.2 * np.arange(30 * 128) / 128)
        assert len(e1.run("template", x, np.array([], int)).result(60).pred) == len(x)
    finally:
        e1.close()                                              # the window closes; the engine stays
    e2, states = connect()
    try:
        assert e2.connected_to_running and states["template"].status == engine.READY
    finally:
        e2.close(stop=True)                                     # "Stop the engine"
    time.sleep(1.0)
    assert process.connect_resident() is None


# ---------------------------------------------------------------- --add-model checks
GOOD = '''import numpy as np
from bench.models.base import ModelAdapter
class M(ModelAdapter):
    name = "toy"; native_fs = 128.0; window_s = 4.0
    def infer(self, w):
        return np.asarray(w, np.float32) * 0.5
def build(ctx):
    return M()
'''
BAD = '''import socket
import numpy as np
from bench.models.base import ModelAdapter
class M(ModelAdapter):
    name = "toy"; native_fs = 128.0; window_s = 4.0
    def infer(self, w):
        try:
            socket.create_connection(("127.0.0.1", 9), timeout=0.2).close()
        except OSError:
            pass
        return np.random.normal(size=np.shape(w)).astype(np.float32)
def build(ctx):
    return M()
'''


def _toy(tmp_path, name, adapter, **manifest):
    d = tmp_path / name
    d.mkdir()
    m = {"id": name, "name": name, "citation": "A. Author. A toy. 2026.", "licence": "MIT", "runtime": "numpy",
         "native_fs": 128, "window_s": 4, **manifest}
    (d / "model.yaml").write_text("\n".join(f"{k}: {v!r}" if isinstance(v, str) else f"{k}: {v}"
                                            for k, v in m.items()) + "\n", encoding="utf-8")
    (d / "adapter.py").write_text(adapter, encoding="utf-8")
    return d


def _add(tmp_path, folder):
    env = dict(os.environ, PPG2ECG_STUDIO_MODELS=str(tmp_path / "models"),
               PPG2ECG_STUDIO_WEIGHTS=str(tmp_path / "weights"))
    (tmp_path / "models").mkdir(exist_ok=True)
    return subprocess.run([sys.executable, str(ROOT / "setup.py"), "--add-model", str(folder)], cwd=str(ROOT),
                          env=env, capture_output=True, text=True, timeout=600)


def test_add_model_accepts_a_good_model(tmp_path):
    p = _add(tmp_path, _toy(tmp_path, "toy_good", GOOD))
    assert p.returncode == 0, p.stdout + p.stderr
    assert (tmp_path / "models" / "toy_good" / "adapter.py").exists() and "Added toy_good" in p.stdout
    for check in ("Interface", "Determinism", "Speed", "Sanity", "Behaviour", "Paperwork"):
        assert check in p.stdout


def test_add_model_refuses_network_and_randomness(tmp_path):
    p = _add(tmp_path, _toy(tmp_path, "toy_bad", BAD))
    assert p.returncode == 1 and "Refused" in p.stdout
    assert "network" in p.stdout and "not declared stochastic" in p.stdout
    assert not (tmp_path / "models" / "toy_bad").exists()


def test_add_model_refuses_a_bad_manifest(tmp_path):
    p = _add(tmp_path, _toy(tmp_path, "toy_fast", GOOD, native_fs=1000, licence=""))
    assert p.returncode == 1 and "1000 Hz" in p.stdout and "licence" in p.stdout
    p = _add(tmp_path, _toy(tmp_path, "template", GOOD))
    assert p.returncode == 1 and "built-in" in p.stdout
