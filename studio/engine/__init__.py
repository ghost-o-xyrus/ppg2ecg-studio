"""Engine: model registry, device choice, reconstruction and scoring of one entry.

v0.1 runs in-process on worker threads; the API below is what the separate engine process will expose in
v0.2, so the window code does not change when it moves out.
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass, field

import numpy as np

from .. import config, scoring

os.environ.setdefault("TQDM_DISABLE", "1")      # PPGFlowECG's sampler would print a progress bar
from .registry import FAILED, LOADING, MISSING, READY, LoadedModel, ModelSpec, discover, load_model  # noqa: F401


@dataclass
class Result:
    model_id: str
    model_name: str
    pred: np.ndarray                 # full-length reconstruction at 128 Hz (stitched, as produced)
    gen_s: float                     # wall-clock time of this model's run
    infer_s: float                   # model inference only
    n_windows: int
    device: str
    vs_ppg: dict = field(default_factory=dict)
    vs_true: dict | None = None      # Track 1 summary, when a true ECG was given
    windows: list | None = None      # per-window Track 1 rows
    seed: int | None = None
    error: str = ""

    @property
    def rt_factor(self):
        return self.gen_s / max(len(self.pred) / config.WORK_FS, 1e-9)

    def row(self, columns):
        d = dict(self.vs_ppg)
        if self.vs_true:
            d.update(self.vs_true)
        d.update(gen_s=self.gen_s, rt_factor=self.rt_factor, device=self.device)
        return [d.get(c.key, float("nan")) for c in columns]


def run_order(ids, specs):
    """Fast models first (measured speed from setup, else the manifest order); the slow sampled models last."""
    import json
    try:
        speed = json.loads((config.WEIGHTS_DIR / "speed.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        speed = {}
    by_id = {s.id: s for s in specs}

    def key(i):
        s = by_id.get(i)
        rt = speed.get(i, {}).get("rt_factor")
        return (bool(s and s.stochastic), rt if rt is not None else 1e9, s.order if s else 99)
    return sorted(ids, key=key)


def reconstruct(lm: LoadedModel, ppg128, seed=0, src=None, segments=None):
    """Whole signal in, whole reconstruction out at 128 Hz (bench.runner.run_record: the model's own windows,
    its preprocessing, overlap 0.5 with tapered stitching, or the stitching its authors require).
    src = (signal, rate) at the file's own rate (intake.model_input); the model is then fed from it, so it is
    resampled once, straight to the model's rate, as in Track 1.
    segments = [(start, end)] in src samples: separate recordings, each reconstructed on its own and placed
    end to end (intake.model_segments)."""
    from bench.record import Record
    from bench.runner import run_record
    x = np.asarray(ppg128, float)
    sx, sfs = (np.asarray(src[0], float), float(src[1])) if src is not None else (x, config.WORK_FS)
    parts = [(0, len(sx))] if not segments else [(int(a), int(b)) for a, b in segments]
    if lm.spec.stochastic:
        np.random.seed(seed)
        if hasattr(lm.adapter, "seed"):             # RDDM, PPGFlowECG: torch.manual_seed(adapter.seed) per run
            lm.adapter.seed = int(seed)
    # where each recording's output starts and ends at 128 Hz (rounded from the start; the last one ends with x)
    edges = [int(round(a0 / sfs * config.WORK_FS)) for a0, _ in parts] + [len(x)]
    preds, inf, nw = [], 0.0, 0
    with lm.lock:                                   # one run per model at a time
        t0 = time.perf_counter()
        for k, (a, b) in enumerate(parts):
            seg = sx[a:b]
            rec = Record("studio", "entry", seg, sfs, seg, sfs)   # ECG slot unused here
            out = run_record(lm.adapter, rec, eval_fs=config.WORK_FS, overlap=config.STITCH_OVERLAP,
                             rng=np.random.default_rng(seed))
            want = max(0, edges[k + 1] - edges[k])
            p = np.asarray(out.pred, float)[:want]
            if 0 < len(p) < want:                   # a sample short after resampling: repeat the last value
                p = np.pad(p, (0, want - len(p)), mode="edge")
            preds.append(p)
            inf += float(out.infer_seconds)
            nw += int(out.n_windows)
        gen = time.perf_counter() - t0
    pred = np.concatenate(preds) if preds else np.zeros(0)
    if 0 < len(pred) < len(x):                      # never shorter than the input
        pred = np.pad(pred, (0, len(x) - len(pred)), mode="edge")
    return pred[: len(x)], gen, inf, nw


def run_model(lm: LoadedModel, ppg128, ppg_peaks, ecg128=None, seed=0, src=None, segments=None) -> Result:
    pred, gen, inf, nw = reconstruct(lm, ppg128, seed, src, segments)
    label = getattr(lm.adapter, "device_label", None)
    if label and label != lm.device:                # an ONNX model fell back from the GPU during this run
        lm.device = label
        lm.info["device"] = label
        lm.info["fell_back"] = True
    r = Result(lm.spec.id, lm.spec.name, pred, gen, inf, nw, lm.device,
               seed=seed if lm.spec.stochastic else None)
    r.vs_ppg = scoring.score_vs_ppg(pred, ppg_peaks)
    if ecg128 is not None:
        r.vs_true, r.windows, _ = scoring.score_vs_true(pred, ecg128)
    return r
