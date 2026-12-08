"""The whole intake: file -> one continuous 128 Hz signal, with every notice raised on the way.

    prep = prepare("recording.csv", "ppg")            # may raise NeedRate / NeedColumn / TooLong / IntakeError
    prep = prepare("recording.csv", "ppg", rate=125)  # ... answered
    ppg, ecg, notices = align(prep_ppg, prep_ecg)     # common time base, trimmed to the overlap
"""
from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .. import config
from . import checks, fs_adjust, window_adjust
from .notices import IntakeError, NeedColumn, NeedRate, Notice, TOAST, TooLong
from .readers import read_any


@dataclass
class Prepared:
    kind: str                     # 'ppg' | 'ecg'
    path: str
    name: str
    x: np.ndarray                 # continuous signal at 128 Hz (PPG possibly flipped upright)
    fs_in: float                  # rate of the file
    fs_source: str
    column: str
    fmt: str
    t0: float | None              # first time stamp of the file (s), if it has a time column
    n_in: int                     # samples in the file (after joining windows)
    seconds: float
    peaks: np.ndarray             # PPG systolic peaks or ECG R peaks (at 128 Hz)
    bpm: float                    # main pulse rate from the spectrum
    inverted: bool = False        # ECG drawn upside-down-corrected
    flipped: bool = False         # PPG flipped upright
    cropped_from: float | None = None
    notices: list = field(default_factory=list)
    embedded: dict = field(default_factory=dict)   # other signals in the same file: name -> (array, fs, t0)
    windows_shape: tuple | None = None
    x_in: np.ndarray | None = None    # the same signal at the file's own rate (what the models are given)
    sha256: str = ""                  # of the input file (finds the same file in the cache)
    segments: list | None = None      # rows kept as separate recordings: [(start, end)] in x_in samples
    segments128: list | None = None   # the same at 128 Hz, in x samples

    @property
    def fs(self):
        return config.WORK_FS

    @property
    def n_beats(self):
        return int(len(self.peaks))


def _size_check(path, limit_mb):
    try:
        mb = os.path.getsize(path) / 1e6
    except OSError as e:
        raise IntakeError("Cannot open file", str(e)) from None
    if limit_mb and mb > limit_mb:
        raise IntakeError("File too large", f"This file is {mb:.0f} MB; the limit is {limit_mb:.0f} MB per file. "
                                            "Large-file mode (for recordings up to 2 h) arrives in a later "
                                            "version; for now, cut the file to 2 minutes.")


def file_sha256(path) -> str:
    h = hashlib.sha256()
    try:
        with open(path, "rb") as f:
            for b in iter(lambda: f.read(1 << 20), b""):
                h.update(b)
    except OSError:
        return ""
    return h.hexdigest()


def from_array(x, fs, kind, *, path="", name="", fs_source="", column="", fmt="", t0=None, limit_s=config.MAX_SECONDS,
               keep_first=False, embedded=None, notes=(), separate=False, sha256=""):
    """Shared tail of the intake for a signal already in memory (2-D = rows of windows; joined into one signal,
    or with separate=True kept as separate recordings that no model looks across)."""
    notices = [Notice(TOAST, "File read", n[0].upper() + n[1:] + ".") for n in notes]
    x = np.asarray(x, float)
    wshape = None
    segs = None
    if x.ndim == 2:
        wshape = x.shape
        if separate and x.shape[0] > 1:
            n_rows, L = x.shape
            segs = [(i * L, (i + 1) * L) for i in range(n_rows)]
            x = x.reshape(-1)
            notices.append(Notice(TOAST, "Separate recordings",
                                  f"The {n_rows} rows of {L / fs:.3g} s are processed as separate recordings: no "
                                  "model looks across their boundaries, which are marked in the plots."))
        else:
            x, n = window_adjust.join_windows(x, fs)
            if n:
                notices.append(n)
    x, n = window_adjust.fill_gaps(x, fs, config.GAP_FILL_S) if segs is None else (x, None)
    if n:
        notices.append(n)
    seconds = len(x) / fs
    cropped = None
    try:
        checks.check_length(seconds, kind, limit_s)
    except TooLong:
        if not keep_first:
            raise
        cropped = seconds
        x = x[: int(round(limit_s * fs))]
        seconds = len(x) / fs
        if segs:
            segs = [(a, min(b, len(x))) for a, b in segs if a < len(x)]
        notices.append(Notice(TOAST, "First part used", f"The file is {cropped / 60:.1f} min long; its first "
                                                        f"{limit_s / 60:.0f} min are used."))
    bpm, n = fs_adjust.check_rate(x, fs, kind)
    if n:
        notices.append(n)
    if segs:                                 # each recording resampled on its own: no filter crosses a boundary
        parts = [fs_adjust.to_work_rate(x[a:b], fs) for a, b in segs]
        x128 = np.concatenate(parts)
        ends = np.cumsum([len(q) for q in parts])
        segs128 = [(int(e - len(q)), int(e)) for e, q in zip(ends, parts)]
    else:
        x128 = fs_adjust.to_work_rate(x, fs)
        segs128 = None
    x_in = x
    inverted = flipped = False
    if kind == "ppg":
        y, peaks, ns = checks.ppg_checks(x128)
        flipped = y is not x128 and bool(np.any(y != x128))
        x128 = y
        x_in = -x if flipped else x
    else:
        peaks, inverted, ns = checks.ecg_checks(x128)
    notices += ns
    return Prepared(kind, str(path), name or Path(path).name, x128, float(fs), fs_source, column, fmt, t0, len(x),
                    len(x128) / config.WORK_FS, np.asarray(peaks, int), bpm, inverted, flipped, cropped, notices,
                    embedded or {}, wshape, x_in, sha256, segs, segs128)


def prepare(path, kind="ppg", settings=None, rate=None, column=None, limit_s=config.MAX_SECONDS,
            limit_mb=config.MAX_MB, keep_first=False, separate=False):
    _size_check(path, limit_mb)
    try:
        raw = read_any(path, kind, column)
    except (IntakeError, NeedColumn, NeedRate):
        raise
    except Exception as e:          # malformed file: report, never crash
        raise IntakeError("Cannot read file", f"{Path(path).name}: {e}") from None
    fs, src = fs_adjust.find_rate(raw, path, settings, rate)
    if not (1.0 <= fs <= 100000.0):
        raise IntakeError("Sampling rate not usable", f"{fs:g} Hz is not a usable sampling rate.")
    emb = {k: (v, fs, raw.t0) for k, v in raw.other_columns.items()}
    return from_array(raw.data, fs, kind, path=path, fs_source=src, column=raw.column, fmt=raw.fmt, t0=raw.t0,
                      limit_s=limit_s, keep_first=keep_first, embedded=emb, notes=raw.notes, separate=separate,
                      sha256=file_sha256(path))


def prepare_embedded(prep: Prepared, name, kind="ecg", limit_s=config.MAX_SECONDS, keep_first=False):
    """A second signal found in the same file (e.g. lead II next to PLETH)."""
    x, fs, t0 = prep.embedded[name]
    separate = prep.segments is not None and np.ndim(x) == 2 and np.shape(x) == tuple(prep.windows_shape or ())
    return from_array(x, fs, kind, path=prep.path, name=f"{prep.name} [{name}]", fs_source=prep.fs_source,
                      column=name, fmt=prep.fmt, t0=t0, limit_s=limit_s, keep_first=keep_first, separate=separate,
                      sha256=prep.sha256)


def align(ppg: Prepared, ecg: Prepared | None):
    """Put PPG and true ECG on one time base (time stamps when both files have them, else both start at 0)
    and trim to the overlap. -> (ppg128, ecg128 or None, notices)."""
    if ecg is None:
        return ppg.x, None, []
    fs = config.WORK_FS
    notices = []
    a, b = ppg.x, ecg.x
    d = _offset(ppg, ecg)
    if d:
        if d > 0:
            a = a[d:]
        else:
            b = b[-d:]
        notices.append(Notice(TOAST, "Aligned by time stamps", f"The true ECG starts {d / fs:+.2f} s from the PPG; "
                                                               "both were aligned by their time stamps."))
    n = min(len(a), len(b))
    if abs(len(a) - len(b)) > fs:
        notices.append(Notice(TOAST, "Different lengths", f"PPG {len(a) / fs:.0f} s and true ECG {len(b) / fs:.0f} s "
                                                          f"differ; the common {n / fs:.0f} s are compared."))
    if n / fs < config.MIN_SECONDS:
        raise IntakeError("Too little overlap", f"The PPG and true ECG overlap for only {n / fs:.1f} s; at least "
                                                f"{config.MIN_SECONDS:.0f} s are needed.")
    return a[:n], b[:n], notices


def _offset(ppg: Prepared, ecg: Prepared | None) -> int:
    """128-Hz samples by which the true ECG starts after the PPG (time stamps), 0 without them."""
    fs = config.WORK_FS
    if ecg is None or ppg.t0 is None or ecg.t0 is None or abs(ppg.t0 - ecg.t0) <= 1.0 / fs:
        return 0
    return int(round((ecg.t0 - ppg.t0) * fs))


def model_input(ppg: Prepared, ecg: Prepared | None, x_aligned):
    """The aligned PPG at the file's own rate -> (signal, rate). The models get this, so each one is
    resampled once, straight to its own rate, as in Track 1 (a detour through 128 Hz changes the 125-Hz
    models' beats slightly)."""
    if ppg.x_in is None:
        return np.asarray(x_aligned, float), config.WORK_FS
    start_s = max(_offset(ppg, ecg), 0) / config.WORK_FS
    i0 = int(round(start_s * ppg.fs_in))
    n = int(round(len(x_aligned) / config.WORK_FS * ppg.fs_in))
    return np.asarray(ppg.x_in[i0:i0 + n], float), float(ppg.fs_in)


def model_segments(ppg: Prepared, ecg: Prepared | None, x_aligned):
    """Separate recordings of the aligned PPG at the file's own rate, [(start, end)] in model_input samples;
    None for one continuous recording."""
    if not ppg.segments:
        return None
    _, fs = model_input(ppg, ecg, x_aligned)
    i0 = int(round(max(_offset(ppg, ecg), 0) / config.WORK_FS * fs))
    n = int(round(len(x_aligned) / config.WORK_FS * fs))
    out = [(max(a - i0, 0), min(b - i0, n)) for a, b in ppg.segments if b > i0 and a - i0 < n]
    return [(a, b) for a, b in out if b - a > 0] or None


def segment_bounds_s(ppg: Prepared, ecg: Prepared | None, x_aligned):
    """Boundaries between separate recordings, in seconds of the aligned signal (for the plots)."""
    segs = model_segments(ppg, ecg, x_aligned)
    if not segs:
        return []
    fs = ppg.fs_in
    return [a / fs for a, _ in segs[1:]]


def aligned_peaks(ppg: Prepared, x_aligned):
    """PPG pulses on the aligned (possibly trimmed) PPG; none if the intake found no pulse wave."""
    from bench import dsp
    if ppg.n_beats == 0:
        return np.array([], int)
    return dsp.detect_ppg_peaks(np.asarray(x_aligned, float), config.WORK_FS)
