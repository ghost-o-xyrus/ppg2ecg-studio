"""Exports: the four options of the design, written from a Snapshot of one entry (no Qt needed).

    1  plots as PNG (200 dpi) + measurements as TXT
    2  plots as vector PDF + measurements as TXT
    3  one PDF: plots on the first page, both tables after
    4  reconstructed ECG files, one per model, the whole input length, in the input's own format (CSV/TXT with
       time and ECG columns, NPY, NPZ with fs) at the input's sampling rate (or 128 Hz) + measurements as TXT

The plots are drawn with Matplotlib from the same processed traces the window shows (same window, rows,
colours, band-pass and delay alignment). The TXT file holds a header (app version, date, input files and their
SHA-256, rates, durations, device, model versions, seeds), the Model comparison table, the Errors vs true ECG
table (or the note that no true ECG was given) and the warnings shown for the entry.
"""
from __future__ import annotations

import datetime as _dt
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .. import config, scoring
from ..display import band, scale, shift

OPTIONS = {
    1: "Plots as PNG + measurements as TXT",
    2: "Plots as PDF + measurements as TXT",
    3: "One PDF with plots and measurements",
    4: "Reconstructed ECG files + measurements as TXT",
}
NO_ECG = ("No true ECG was given, so there is nothing to measure errors against. Add one in the True ECG tab "
          "and run again.")


@dataclass
class Snapshot:
    """Everything an export needs about one entry."""
    ppg: object                           # intake.Prepared
    ecg: object | None
    ppg128: np.ndarray                    # aligned PPG at 128 Hz
    ecg128: np.ndarray | None
    rpeaks: np.ndarray                    # true R peaks (128-Hz samples of the aligned signal)
    results: list                         # engine.Result, in list order
    start_s: float = 0.0                  # aligned signal starts this many seconds into the PPG file
    plot_start: float = 0.0
    plot_length: float = config.PLOT_DEFAULT_S
    align: bool = True
    show_rpeaks: bool = True
    band: bool = True
    notices: list = field(default_factory=list)   # [(title, text)]
    device: str = ""
    versions: dict = field(default_factory=dict)  # model id -> version
    bounds_s: list = field(default_factory=list)  # boundaries between separate recordings (s)
    created: _dt.datetime | None = None

    @property
    def duration(self):
        return len(self.ppg128) / config.WORK_FS

    @property
    def has_ecg(self):
        return self.ecg128 is not None


def default_prefix(snap: Snapshot, when: _dt.datetime | None = None) -> str:
    when = when or _dt.datetime.now()
    stem = Path(snap.ppg.name).stem.replace(" ", "_") or "ppg"
    return f"{stem}_{when:%Y-%m-%d}"


def files_for(option: int, prefix: str, snap: Snapshot) -> list[str]:
    """File names an export would write (to warn before replacing)."""
    names = {1: [f"{prefix}_plots.png"], 2: [f"{prefix}_plots.pdf"], 3: [f"{prefix}_report.pdf"],
             4: [f"{prefix}_ecg_{r.model_id}.{_ext(snap)}" for r in snap.results]}[option]
    if option != 3:
        names.append(f"{prefix}_measurements.txt")
    return names


# ---------------------------------------------------------------- TXT
def _describe(p, label):
    if p is None:
        return [f"{label}: none"]
    lines = [f"{label}: {p.name}",
             f"  SHA-256: {p.sha256 or '-'}",
             f"  sampling rate: {p.fs_in:g} Hz ({p.fs_source}), converted to {config.WORK_FS:g} Hz",
             f"  length used: {p.seconds:.1f} s" + (f" (first part of a {p.cropped_from:.1f} s file)"
                                                    if p.cropped_from else ""),
             f"  column: {p.column}; format: {p.fmt}"]
    if p.windows_shape:
        how = "kept as separate recordings" if p.segments else "joined into one signal"
        lines.append(f"  layout: {p.windows_shape[0]} rows of {p.windows_shape[1]} samples, {how}")
    if getattr(p, "flipped", False):
        lines.append("  flipped upright (it was upside down)")
    if getattr(p, "inverted", False):
        lines.append("  upside down; drawn upright")
    return lines


def report_txt(snap: Snapshot) -> str:
    now = snap.created or _dt.datetime.now()
    out = [f"{config.APP_NAME} {config.APP_VERSION}: measurements", f"Date: {now:%Y-%m-%d %H:%M}", ""]
    out += _describe(snap.ppg, "PPG")
    out += _describe(snap.ecg, "True ECG")
    out += ["", f"Signal compared: {snap.duration:.1f} s at {config.WORK_FS:g} Hz"
                + (f", starting {snap.start_s:.2f} s into the PPG file" if snap.start_s else ""),
            f"Device: {snap.device or '-'}", "", "Models:"]
    for r in snap.results:
        bits = [f"version {snap.versions.get(r.model_id, '-')}", f"device {r.device}",
                f"generation time {r.gen_s:.3f} s"]
        if r.seed is not None:
            bits.append(f"seed {r.seed}")
        if r.error:
            bits.append(f"error: {r.error}")
        out.append(f"  {r.model_name}: " + ", ".join(bits))
    out += ["", scoring.text_table(scoring.COMPARISON, snap.results, "Model comparison"), ""]
    if snap.has_ecg:
        out.append(scoring.text_table(scoring.ERRORS, snap.results, "Errors vs true ECG (Track 1 scorer)"))
    else:
        out += ["Errors vs true ECG", NO_ECG]
    out += ["", "Column meanings:"]
    for c in scoring.COMPARISON + (scoring.ERRORS if snap.has_ecg else []):
        if c.tip:
            out.append(f"  {c.label}{f' ({c.unit})' if c.unit else ''}: {c.tip}")
    out += ["", "Warnings shown:" if snap.notices else "Warnings shown: none"]
    out += [f"  {t}: {x}" for t, x in snap.notices]
    return "\n".join(out) + "\n"


# ---------------------------------------------------------------- plots
def _traces(snap: Snapshot):
    """(key, name, colour, y, right text) per row, processed exactly as the window draws them."""
    from ..ui import theme
    rows = [("ppg", "PPG", theme.PPG, scale(snap.ppg128), f"{snap.duration:.0f} s")]
    if snap.has_ecg:
        y = band(snap.ecg128, snap.band)
        if snap.ecg is not None and snap.ecg.inverted:
            y = -y
        rows.append(("ecg", "True ECG", theme.INK, scale(y), ""))
    for r in snap.results:
        y = scale(band(r.pred, snap.band))
        if snap.has_ecg and snap.align and r.vs_true:
            y = shift(y, scoring.display_shift(r.vs_true))
        rows.append((r.model_id, r.model_name, theme.BLUE if r.model_id == "template" else theme.GREY, y,
                     f"{r.gen_s:.2f} s"))
    return rows


def figure(snap: Snapshot):
    from matplotlib.figure import Figure
    from ..ui import theme
    rows = _traces(snap)
    fs = config.WORK_FS
    t0 = max(0.0, min(snap.plot_start, max(0.0, snap.duration - config.PLOT_MIN_S)))
    t1 = min(snap.duration, t0 + snap.plot_length)
    i0, i1 = int(t0 * fs), int(round(t1 * fs))
    fig = Figure(figsize=(12, 0.9 + 0.62 * len(rows)))
    axes = fig.subplots(len(rows), 1, sharex=True, squeeze=False)[:, 0]
    t = np.arange(i0, i1) / fs
    peaks = [p / fs for p in np.asarray(snap.rpeaks) if i0 <= p < i1] if snap.show_rpeaks and snap.has_ecg else []
    for ax, (key, name, color, y, right) in zip(axes, rows):
        ax.plot(t, np.asarray(y)[i0:i1], color=color, lw=0.9)
        for p in peaks:
            ax.axvline(p, color=theme.RPEAK, lw=0.6, ls="--", zorder=0)
        for b in snap.bounds_s:
            if t0 < b < t1:
                ax.axvline(b, color=theme.ORANGE, lw=0.8, zorder=0)
        ax.set_ylim(-1.35, 1.35)
        ax.set_yticks([])
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.spines["bottom"].set_color(theme.LINE)
        ax.set_ylabel(name, rotation=0, ha="right", va="center", color=color if key == "template" else theme.INK,
                      fontsize=9)
        ax.text(1.005, 0.5, right, transform=ax.transAxes, va="center", ha="left", fontsize=8, color=theme.MUTED)
        ax.tick_params(axis="x", colors=theme.MUTED, labelsize=8, bottom=ax is axes[-1])
    axes[-1].set_xlim(t0, t1)
    axes[-1].set_xlabel("time (s)", fontsize=9, color=theme.MUTED)
    title = f"{snap.ppg.name}  ·  {t0:.1f}–{t1:.1f} s of {snap.duration:.1f} s"
    if snap.has_ecg and snap.align:
        title += "  ·  reconstructions aligned to the true ECG"
    fig.suptitle(title, x=0.01, ha="left", fontsize=10, color=theme.INK)
    fig.subplots_adjust(left=0.13, right=0.93, top=1 - 0.45 / fig.get_figheight(), bottom=0.5 / fig.get_figheight(),
                        hspace=0.15)
    return fig


def _text_pages(pdf, text, title):
    from matplotlib.figure import Figure
    lines = text.splitlines()
    per = 62
    for k in range(0, len(lines), per):
        fig = Figure(figsize=(11.69, 8.27))
        fig.text(0.03, 0.97, title + (f" (continued)" if k else ""), fontsize=10, va="top")
        fig.text(0.03, 0.93, "\n".join(lines[k:k + per]), family="monospace", fontsize=5.6, va="top")
        pdf.savefig(fig)


# ---------------------------------------------------------------- reconstructions
def _ext(snap: Snapshot) -> str:
    return {"csv": "csv", "txt": "txt", "npy": "npy", "npz": "npz"}.get(str(snap.ppg.fmt).lower(), "csv")


def _to_rate(pred, fs, snap: Snapshot):
    from bench import dsp
    pred = np.asarray(pred, float)
    if fs == config.WORK_FS:
        return pred
    segs = snap.ppg.segments128 if snap.ppg.segments128 and not snap.start_s else None
    if segs:                               # separate recordings: resampled one by one
        return np.concatenate([dsp.resample(pred[a:b], config.WORK_FS, fs) for a, b in segs if b <= len(pred)])
    return dsp.resample(pred, config.WORK_FS, fs)


def write_reconstruction(snap: Snapshot, r, path: Path, rate128=False) -> Path:
    fs = config.WORK_FS if rate128 else float(snap.ppg.fs_in)
    y = _to_rate(r.pred, fs, snap)
    t_first = (snap.ppg.t0 or 0.0) + snap.start_s
    ext = path.suffix.lstrip(".")
    if ext in ("csv", "txt"):
        t = t_first + np.arange(len(y)) / fs
        with open(path, "w", newline="\n", encoding="utf-8") as f:
            f.write(f"# {r.model_name} reconstruction of {snap.ppg.name}, fs={fs:g} Hz ({config.APP_NAME} "
                    f"{config.APP_VERSION})\n")
            f.write("time_s,ecg\n")
            np.savetxt(f, np.column_stack([t, y]), delimiter=",", fmt=["%.6f", "%.6f"])
    elif ext == "npy":
        shp = snap.ppg.windows_shape
        if snap.ppg.segments and shp and not rate128 and len(y) == shp[0] * shp[1]:
            y = y.reshape(shp)             # separate recordings in, rows out
        np.save(path, y.astype(np.float32))
    else:
        np.savez(path, ecg=y.astype(np.float32), fs=np.float64(fs), t0=np.float64(t_first))
    return path


# ---------------------------------------------------------------- the four options
def export(snap: Snapshot, option: int, folder, prefix: str, rate128: bool = False) -> list[Path]:
    """Write one export; returns the files written."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    written = []
    if option in (1, 2):
        fig = figure(snap)
        p = folder / f"{prefix}_plots.{'png' if option == 1 else 'pdf'}"
        fig.savefig(p, dpi=200 if option == 1 else None, facecolor="white")
        written.append(p)
    elif option == 3:
        from matplotlib.backends.backend_pdf import PdfPages
        p = folder / f"{prefix}_report.pdf"
        with PdfPages(p) as pdf:
            pdf.savefig(figure(snap), facecolor="white")
            _text_pages(pdf, report_txt(snap), f"{config.APP_NAME}: measurements")
        written.append(p)
    elif option == 4:
        for r in snap.results:
            written.append(write_reconstruction(snap, r, folder / f"{prefix}_ecg_{r.model_id}.{_ext(snap)}", rate128))
    else:
        raise ValueError(f"unknown export option {option}")
    if option != 3:
        p = folder / f"{prefix}_measurements.txt"
        p.write_text(report_txt(snap), encoding="utf-8", newline="\n")
        written.append(p)
    return written
