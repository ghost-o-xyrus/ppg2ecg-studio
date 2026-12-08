"""Processing of traces for display, shared by the window and the exports (no Qt here): robust scaling, the
scorer's 0.5-40 Hz band-pass, and the shift that removes a reconstruction's constant delay."""
from __future__ import annotations

import numpy as np

from . import config


def scale(y):
    """Robust scaling to about [-1, 1] (percentiles, so one artefact does not flatten the trace)."""
    y = np.asarray(y, float)
    if len(y) == 0 or np.ptp(y) < 1e-12:
        return np.zeros_like(y)
    lo, hi = np.percentile(y, [0.5, 99.5])
    if hi - lo < 1e-12:
        lo, hi = y.min(), y.max()
    return (y - (lo + hi) / 2) / ((hi - lo) / 2)


def band(y, on=True):
    from bench import dsp
    y = np.asarray(y, float)
    if not on or len(y) < 64 or np.ptp(y) < 1e-12:
        return y
    return dsp.bandpass(y, config.WORK_FS, 0.5, 40.0, order=2)


def shift(y, k):
    """Move a trace k samples earlier (k > 0) keeping its length; the gap is left empty (NaN)."""
    if k == 0:
        return y
    out = np.full_like(y, np.nan)
    if k > 0:
        out[:-k] = y[k:]
    else:
        out[-k:] = y[:k]
    return out
