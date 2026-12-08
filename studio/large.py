"""Large-file mode: a whole long recording (up to 2 h) reconstructed to disk in chunks (no Qt here).

The file is cut into 5-min chunks. Each model reconstructs every chunk with one of its own windows of extra
signal on both sides and keeps only the chunk itself, so the joined output has no seams; each chunk is written
to disk as soon as it is done, so memory stays low. The measurements are made chunk by chunk and combined at the
end as length-weighted means. The result is written in export option 4's format (one file per model in the
input's own format, plus a TXT file). The job can be cancelled between models; the partial files are deleted.
"""
from __future__ import annotations

import datetime as _dt
import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import config, scoring

CHUNK_S = 300.0                 # 5-min chunks
PREVIEW_S = 60.0                # preview length (adjustable 30-120 s)
PREVIEW_RANGE = (30.0, 120.0)
MAX_SECONDS = 7200.0            # 2 h
MAX_MB = 500.0
SPEED_FILE = config.WEIGHTS_DIR / "speed.json"
UNKNOWN_RT = 0.05               # assumed real-time factor of a model never measured at setup


class Cancelled(Exception):
    pass


def speeds() -> dict:
    try:
        return json.loads(SPEED_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def estimate_s(seconds: float, ids, speed=None) -> float:
    """Expected run time: the recording's length x each selected model's measured real-time factor, summed."""
    speed = speeds() if speed is None else speed
    return float(seconds) * sum(float(speed.get(i, {}).get("rt_factor") or UNKNOWN_RT) for i in ids)


def fmt_minutes(s: float) -> str:
    if s < 90:
        return f"{max(1, round(s))} s"
    m = s / 60
    return f"{m:.0f} min" if m < 90 else f"{m / 60:.1f} h"


def chunks(n: int, fs: float, chunk_s: float = CHUNK_S, min_last_s: float = 30.0):
    """Core ranges [(a, b)] in samples covering 0..n; a short last piece joins the chunk before it."""
    step = max(1, int(round(chunk_s * fs)))
    out = [(a, min(a + step, n)) for a in range(0, n, step)]
    if len(out) > 1 and (out[-1][1] - out[-1][0]) < min_last_s * fs:
        out[-2:] = [(out[-2][0], n)]
    return out


@dataclass
class ModelSummary:
    model_id: str
    model_name: str
    device: str = "CPU"
    gen_s: float = 0.0
    seconds: float = 0.0
    vs_ppg: dict = field(default_factory=dict)
    vs_true: dict | None = None
    seed: int | None = None
    error: str = ""
    _acc: dict = field(default_factory=dict, repr=False)

    @property
    def rt_factor(self):
        return self.gen_s / max(self.seconds, 1e-9)

    def row(self, columns):
        d = dict(self.vs_ppg)
        if self.vs_true:
            d.update(self.vs_true)
        d.update(gen_s=self.gen_s, rt_factor=self.rt_factor, device=self.device)
        return [d.get(c.key, float("nan")) for c in columns]


def _accumulate(acc: dict, metrics: dict, w: float):
    for k, v in (metrics or {}).items():
        if isinstance(v, (bool, np.bool_)):
            continue
        if isinstance(v, (int, float, np.integer, np.floating)) and math.isfinite(float(v)):
            s, ws = acc.get(k, (0.0, 0.0))
            acc[k] = (s + float(v) * w, ws + w)
        elif isinstance(v, str) and v and v != "-":
            acc.setdefault("__text__" + k, set()).add(v)


def _combine(acc: dict) -> dict:
    out = {}
    for k, v in acc.items():
        if k.endswith("__sum"):
            continue
        if k.startswith("__text__"):
            out[k[8:]] = ", ".join(sorted(v))
        else:
            out[k] = v[0] / v[1] if v[1] else float("nan")
    for k in ("beats", "pulses"):                 # counts add up over chunks
        if k + "__sum" in acc:
            out[k] = acc[k + "__sum"][0]
    return out


def _on_grid(lm, start, fs):
    """Move a chunk's start back onto the model's own window grid (as in a whole-file run), so its windows
    fall where they would have fallen anyway."""
    ad = lm.adapter
    mode = getattr(ad, "stitching", None)
    ovl = 0.0 if mode == "concat" else 0.5 if mode == "center" else config.STITCH_OVERLAP
    hop_native = max(1, int(round(ad.window_len * (1.0 - ovl))))
    hop = hop_native * fs / float(ad.native_fs)                  # in samples of the file
    if start <= 0:
        return 0
    k = int(start // hop)
    g = int(round(k * hop))
    return g if abs(k * hop - g) < 1e-6 or fs == ad.native_fs else max(0, int(start))


def run_large(models, x, fs, ecg=None, ecg_fs=None, *, out_dir, prefix, fmt="csv", rate128=False, t0=0.0,
              chunk_s=CHUNK_S, seed=0, progress=None, cancelled=lambda: False, source_name="", notices=()):
    """Reconstruct the whole recording x (at fs) with every loaded model; returns (files, summaries).
    progress(model_id, done_s, total_s) is called after each chunk of each model."""
    from bench import dsp
    from .engine import reconstruct
    x = np.asarray(x, float)
    n = len(x)
    total = n / fs
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fs_out = config.WORK_FS if rate128 else float(fs)
    parts = {lm.spec.id: out_dir / f"{prefix}_ecg_{lm.spec.id}.part" for lm in models}
    sums = {lm.spec.id: ModelSummary(lm.spec.id, lm.spec.name, lm.device,
                                     seed=seed if lm.spec.stochastic else None) for lm in models}
    ecg = None if ecg is None else np.asarray(ecg, float)
    try:
        for f in parts.values():
            f.write_bytes(b"")
        for k, (a, b) in enumerate(chunks(n, fs, chunk_s)):
            core_s = (b - a) / fs
            for lm in models:
                if cancelled():
                    raise Cancelled()
                sm = sums[lm.spec.id]
                ov = int(math.ceil(float(lm.spec.window_s) * fs))          # one model window on each side
                ea, eb = max(0, _on_grid(lm, a - ov, fs)), min(n, b + ov)
                seg = x[ea:eb]
                ppg128 = dsp.resample(seg, fs, config.WORK_FS)
                t = time.perf_counter()
                try:
                    pred128, _, _, _ = reconstruct(lm, ppg128, seed=seed + k, src=(seg, fs))
                except Exception as e:  # noqa: BLE001 - one model failing does not stop the others
                    sm.error = f"{type(e).__name__}: {e}"
                    pred128 = np.zeros(len(ppg128))
                sm.gen_s += time.perf_counter() - t
                sm.seconds += core_s
                sm.device = getattr(lm.adapter, "device_label", None) or lm.device
                # the output at its rate, cut back to the chunk itself
                y = pred128 if rate128 else dsp.resample(pred128, config.WORK_FS, fs_out)
                i0 = int(round((a - ea) / fs * fs_out))
                i1 = i0 + int(round(core_s * fs_out))
                core = np.asarray(y[i0:i1], np.float32)
                if len(core) < i1 - i0:
                    core = np.pad(core, (0, i1 - i0 - len(core)))
                with open(parts[lm.spec.id], "ab") as f:
                    core.tofile(f)
                # measurements of this chunk (at 128 Hz, the chunk itself only)
                j0 = int(round((a - ea) / fs * config.WORK_FS))
                j1 = j0 + int(round(core_s * config.WORK_FS))
                p128 = pred128[j0:j1]
                q128 = ppg128[j0:j1]
                vp = scoring.score_vs_ppg(p128, dsp.detect_ppg_peaks(q128, config.WORK_FS))
                _accumulate(sm._acc, vp, core_s)
                for c in ("beats", "pulses"):
                    s0, _ = sm._acc.get(c + "__sum", (0.0, 1.0))
                    sm._acc[c + "__sum"] = (s0 + float(vp.get(c, 0) or 0), 1.0)
                if ecg is not None:
                    e_seg = ecg[int(a / fs * ecg_fs): int(b / fs * ecg_fs)]
                    e128 = dsp.resample(e_seg, ecg_fs, config.WORK_FS)[: len(p128)]
                    if len(e128) >= config.EVAL_WINDOW_S * config.WORK_FS:
                        vt, _, _ = scoring.score_vs_true(p128[: len(e128)], e128)
                        _accumulate(sm._acc.setdefault("__true__", {}), vt, core_s)
                if progress:
                    progress(lm.spec.id, b / fs, total)
        files = []
        ext = {"csv": "csv", "txt": "txt", "npy": "npy", "npz": "npz"}.get(str(fmt).lower(), "csv")
        for lm in models:
            mid = lm.spec.id
            sm = sums[mid]
            true_acc = sm._acc.pop("__true__", None)
            sm.vs_ppg = _combine(sm._acc)
            sm.vs_true = _combine(true_acc) if true_acc else None
            files.append(_finish(parts[mid], out_dir / f"{prefix}_ecg_{mid}.{ext}", fs_out, t0, sm.model_name,
                                 source_name))
        txt = out_dir / f"{prefix}_measurements.txt"
        txt.write_text(report(list(sums.values()), total, fs, source_name, ecg is not None, chunk_s, notices,
                              rate128), encoding="utf-8", newline="\n")
        files.append(txt)
        return files, list(sums.values())
    except BaseException:
        for f in parts.values():
            f.unlink(missing_ok=True)
        raise


def _finish(part: Path, dest: Path, fs, t0, model_name, source_name) -> Path:
    """Turn the raw float32 part file into the input's format, without loading it whole for CSV/TXT."""
    y = np.memmap(part, dtype=np.float32, mode="r") if part.stat().st_size else np.zeros(0, np.float32)
    ext = dest.suffix.lstrip(".")
    if ext in ("csv", "txt"):
        with open(dest, "w", newline="\n", encoding="utf-8") as f:
            f.write(f"# {model_name} reconstruction of {source_name}, fs={fs:g} Hz ({config.APP_NAME} "
                    f"{config.APP_VERSION}, large-file mode)\n")
            f.write("time_s,ecg\n")
            step = 1 << 16
            for i in range(0, len(y), step):
                block = np.asarray(y[i:i + step], float)
                t = t0 + (i + np.arange(len(block))) / fs
                np.savetxt(f, np.column_stack([t, block]), delimiter=",", fmt=["%.6f", "%.6f"])
    elif ext == "npy":
        out = np.lib.format.open_memmap(dest, mode="w+", dtype=np.float32, shape=(len(y),))
        out[:] = y
        out.flush()
        del out
    else:
        np.savez(dest, ecg=np.asarray(y), fs=np.float64(fs), t0=np.float64(t0))
    del y
    part.unlink(missing_ok=True)
    return dest


def report(sums, total_s, fs, source_name, has_ecg, chunk_s, notices=(), rate128=False) -> str:
    now = _dt.datetime.now()
    out = [f"{config.APP_NAME} {config.APP_VERSION}: measurements (large-file mode)", f"Date: {now:%Y-%m-%d %H:%M}",
           "", f"PPG: {source_name}", f"  length: {total_s / 60:.1f} min at {fs:g} Hz",
           f"  reconstructions written at {config.WORK_FS if rate128 else fs:g} Hz",
           f"Measured in {chunk_s / 60:.0f}-min chunks; every value is the length-weighted mean over the chunks "
           "(beats and pulses are totals).", "", "Models:"]
    for s in sums:
        bits = [f"device {s.device}", f"generation time {s.gen_s:.1f} s"]
        if s.seed is not None:
            bits.append(f"seed {s.seed} (+ chunk number)")
        if s.error:
            bits.append(f"error: {s.error}")
        out.append(f"  {s.model_name}: " + ", ".join(bits))
    out += ["", scoring.text_table(scoring.COMPARISON, sums, "Model comparison"), ""]
    if has_ecg:
        out.append(scoring.text_table(scoring.ERRORS, sums, "Errors vs true ECG (Track 1 scorer)"))
    else:
        out += ["Errors vs true ECG", "No true ECG was given, so there is nothing to measure errors against."]
    out += ["", "Warnings shown:" if notices else "Warnings shown: none"]
    out += [f"  {t}: {x}" for t, x in notices]
    return "\n".join(out) + "\n"
