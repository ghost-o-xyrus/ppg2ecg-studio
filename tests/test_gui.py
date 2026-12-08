"""The window, driven without a screen (Qt offscreen): load models, drop a file with PPG + ECG columns, run,
read the metrics, change display options, remove the ECG, drop a too-short file. Skipped if PySide6 is absent."""
import os
import time

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")
pytest.importorskip("pyqtgraph")

from conftest import write_csv  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from studio import config  # noqa: E402
from studio.ui import main_window  # noqa: E402

from pathlib import Path  # noqa: E402

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


FAST = ("template", "zhu_dct", "yalcin2026", "p2e_wgan")   # quick on any CPU (the sampled models take minutes
                                                          # on a laptop on battery)


def wait(app, cond, timeout=180.0):
    t = time.time()
    while not cond():
        app.processEvents()
        time.sleep(0.01)
        if time.time() - t > timeout:
            raise AssertionError("timed out")


@pytest.fixture(scope="module")
def app():
    a = QApplication.instance() or QApplication([])
    from studio.ui import theme
    a.setStyleSheet(theme.QSS)
    return a


def test_window_flow(app, synth, tmp_path, monkeypatch):
    from studio.cache import Cache
    shown = []
    monkeypatch.setattr(main_window, "popup", lambda parent, title, text, **k: shown.append(title) or None)
    w = main_window.MainWindow(config.Settings(tmp_path / "settings.json"), cache=Cache(tmp_path / "cache"))
    w.show()
    wait(app, lambda: len(w.models) == len(w.specs))
    assert w.models["template"].status == "ready"
    assert not w.models_panel.run_all.isEnabled()                      # nothing loaded yet

    t = np.arange(len(synth.ppg)) / synth.ppg_fs
    f = write_csv(tmp_path / "rec.csv", [t, synth.ppg, synth.ecg], ["time", "ppg", "ecg"])
    w.open_file(str(f), "ppg")
    wait(app, lambda: w.aligned is not None and w.aligned[1] is not None)
    assert w.models_panel.run_all.isEnabled()
    assert w.models_panel.length.toolTip() != "Drop a PPG file first"   # tooltips explain the control again
    assert w.models_panel.start.toolTip() != "Drop a PPG file first"
    assert "ppg" in w.plots.rows and "ecg" in w.plots.rows and "template" in w.plots.rows

    assert not w.plots.b_export.isEnabled()                              # nothing to export yet
    w.run([i for i in w.models_panel.selected() if i in FAST])
    wait(app, lambda: not w.busy and "template" in w.results)
    r = w.results["template"]
    assert r.vs_true is not None and r.vs_true["r_f1_dc"] > 0.9
    assert w.plots.b_metrics.isEnabled()
    if len(w.results) > 1:                                               # Run all with several models opens it
        assert w.drawer.isVisible()
        w.toggle_metrics()
        assert not w.drawer.isVisible()
    w.toggle_metrics()
    assert w.drawer.isVisible() and w.drawer.t_cmp.rowCount() == len(w.results)
    assert w.drawer.t_err.rowCount() == len(w.results) and w.drawer.err_stack.currentIndex() == 0

    assert w.plots.b_export.isEnabled() and w.a_save.isEnabled()
    wait(app, lambda: w.cache.count() == 1)                              # the run was saved
    entry = w.cache_id
    got = []
    w.export_to(4, tmp_path / "out", "rec", done_cb=got.append)         # reconstructions + TXT
    wait(app, lambda: got)
    names = {f.name for f in got[0]}
    assert "rec_measurements.txt" in names and "rec_ecg_template.csv" in names
    got.clear()
    w.export_to(1, tmp_path / "out", "plots", done_cb=got.append)
    wait(app, lambda: got)
    assert (tmp_path / "out" / "plots_plots.png").stat().st_size > 10_000

    for a in (w.plots.a_align, w.plots.a_band, w.plots.a_rpeaks):     # display options redraw without error
        a.setChecked(False)
        app.processEvents()
        a.setChecked(True)
    w.models_panel.length.setValue(5)
    w.models_panel.start.setValue(12)

    before = dict(w.results)
    w.remove_input("ppg")
    assert not w.results and not w.plots.b_export.isEnabled()
    w.open_entry(entry)                                                  # File > Recent: the saved entry again
    assert set(w.results) == set(before) and w.aligned[1] is not None and w.cache_id == entry
    assert abs(w.results["template"].vs_true["r_f1_dc"] - before["template"].vs_true["r_f1_dc"]) < 1e-9
    assert w.plots.b_export.isEnabled()

    w.remove_input("ecg")
    assert w.aligned[1] is None and not w.results and "ecg" not in w.plots.rows
    w.toasts.show("Inputs changed", "again")                            # the same notice is not stacked twice
    assert sum(t.title == "Inputs changed" for t in w.toasts.toasts) == 1
    gone = w.toasts.toasts[-1]
    gone.close_now()
    assert not gone.isVisible()                                         # closing hides it at once
    w.run(["template"])
    wait(app, lambda: not w.busy and "template" in w.results)
    w.update_drawer()
    assert w.drawer.err_stack.currentIndex() == 1                       # "No true ECG was given"

    np.save(tmp_path / "short_250Hz.npy", synth.ppg[:1000])
    w.open_file(str(tmp_path / "short_250Hz.npy"), "ppg")
    wait(app, lambda: "File too short" in shown)
    assert w.ppg is not None and w.ppg.name == "rec.csv"                 # the earlier file stays
    w.close()


def test_large_file_and_compare(app, tmp_path, monkeypatch):
    """Large-file mode: a 4-min file is previewed, then reconstructed whole to disk; then the entry is compared
    with another one side by side."""
    from bench.datasets import make_synthetic
    from studio.cache import Cache
    monkeypatch.setattr(main_window, "popup", lambda *a, **k: None)
    w = main_window.MainWindow(config.Settings(tmp_path / "settings.json"), cache=Cache(tmp_path / "cache"))
    w.show()
    wait(app, lambda: len(w.models) == len(w.specs))
    for i, row in w.models_panel.rows.items():
        row.check.setChecked(i in ("template", "zhu_dct"))
    r = make_synthetic(subject="long", duration=240.0, fs=125.0, hr=66.0, seed=4)
    t = np.arange(len(r.ppg)) / 125.0
    f = write_csv(tmp_path / "long.csv", [t, r.ppg, r.ecg], ["time", "ppg", "ecg"])
    w.large_folder = str(tmp_path / "whole")
    w.input.set_large(True)
    w.open_file(str(f), "ppg")
    wait(app, lambda: w.large_job is not None or (tmp_path / "whole").exists())
    assert w.large_full is not None and w.ppg.seconds == pytest.approx(60, abs=0.1)   # the preview
    assert w.large_bar.isVisible() or w.large_job is None
    wait(app, lambda: w.large_job is None and w.results)
    files = sorted(p.name for p in (tmp_path / "whole").iterdir())
    assert any(n.endswith("_whole_ecg_template.csv") for n in files) and any(n.endswith("measurements.txt")
                                                                              for n in files)
    rows = np.loadtxt(tmp_path / "whole" / next(n for n in files if n.endswith("ecg_template.csv")), delimiter=",",
                      skiprows=2)
    assert len(rows) == len(t) and not w.large_bar.isVisible()
    wait(app, lambda: w.cache.count() == 1)
    first = w.cache_id

    w.large_folder = None
    w.input.set_large(False)
    w.remove_input("ppg")
    w.open_file(str(EXAMPLES / "bidmc_45_ppg_ecg_90s.npz"), "ppg")
    wait(app, lambda: w.aligned is not None and w.aligned[1] is not None)
    w.run(["template"])
    wait(app, lambda: not w.busy and w.results and w.cache.count() == 2)
    assert w.plots.b_compare.isEnabled()
    w.show_compare(first)
    assert w.plots.rows2 and w.plots.glw2.isVisible() and "template" in w.plots.rows2
    w.update_drawer()
    assert w.drawer.tabs.indexOf(w.drawer.both) >= 0
    w.close_compare()
    assert not w.plots.rows2 and w.drawer.tabs.indexOf(w.drawer.both) < 0
    w.close()
