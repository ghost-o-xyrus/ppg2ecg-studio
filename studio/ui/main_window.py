"""The main window: input (top left), models (top right), plots (bottom), metrics drawer, notifications."""
from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np
from PySide6.QtCore import QPointF, QSize, Qt, QTimer, QUrl
from PySide6.QtGui import QAction, QColor, QDesktopServices, QIcon, QKeySequence, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import QFileDialog, QInputDialog, QLabel, QMainWindow, QSplitter, QVBoxLayout, QWidget

from .. import config, engine, export, intake, large
from ..cache import Cache, fmt_bytes, outdated
from ..engine import device as devmod
from ..engine.process import Engine, EngineCrashed
from ..intake import IntakeError, NeedColumn, NeedRate, TooLong
from ..scoring import display_shift
from . import theme
from .export_dialog import ExportDialog
from .large_bar import LargeJobBar
from .input_panel import InputPanel
from .metrics_drawer import MetricsDrawer
from .model_panel import ModelPanel
from .plots import PlotArea, band, scale, shift
from .widgets import FILE_FILTER, RateDialog, ToastHost, dispatcher, fmt_duration, in_gui, popup, start


def app_icon() -> QIcon:
    pm = QPixmap(64, 64)
    pm.fill(Qt.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.Antialiasing)
    p.setPen(Qt.NoPen)
    p.setBrush(QColor(theme.BLUE))
    p.drawRoundedRect(2, 2, 60, 60, 14, 14)
    path = QPainterPath(QPointF(8, 36))
    for x, y in ((20, 36), (25, 30), (29, 36), (33, 36), (37, 12), (41, 50), (45, 36), (56, 36)):
        path.lineTo(QPointF(x, y))
    pen = QPen(QColor("white"), 4.5)
    pen.setJoinStyle(Qt.RoundJoin)
    pen.setCapStyle(Qt.RoundCap)
    p.setPen(pen)
    p.setBrush(Qt.NoBrush)
    p.drawPath(path)
    p.end()
    return QIcon(pm)


class MainWindow(QMainWindow):
    def __init__(self, settings: config.Settings, cache: Cache | None = None):
        super().__init__()
        self.settings = settings
        self.cache = cache if cache is not None else Cache()
        self.cache_id = None            # cache entry of the current inputs (set at the first saved run)
        self.align_notes = []           # notices raised while aligning the current inputs
        self.large_folder = None        # large-file mode on: where the whole-file reconstructions go
        self.large_full = None          # the whole long PPG (intake.Prepared); self.ppg is then its preview
        self.large_ecg_full = None
        self.large_pending = False      # start the whole-file job after the preview run
        self.large_job = None           # (job id, future) while a large file is reconstructed
        self.large_frac = {}
        self.large_t0 = 0.0
        self.compare = None             # (entry id, cache.Saved) shown beside the current entry
        self.setWindowTitle(config.APP_NAME)
        self.setWindowIcon(app_icon())
        self.resize(1420, 900)
        self.setMinimumSize(QSize(1080, 700))
        self.setAcceptDrops(True)

        self.device = devmod.probe(settings.get("device", "auto"))
        self.specs = engine.discover()
        self.models: dict = {}           # id -> engine.process.ModelState once loaded (or failed)
        self.engine = None
        self.model_src = None            # the aligned PPG at the file's own rate (what the models get)
        self.model_segs = None           # separate recordings in it, or None
        self.ppg = None                 # intake.Prepared
        self.ecg = None
        self.ecg_from_ppg_file = False
        self.aligned = None             # (ppg128, ecg128 or None, ppg peaks, true R peaks)
        self.entry = 0                  # bumps whenever the inputs change; stale results are dropped
        self.results: dict[str, engine.Result] = {}
        self.busy = False
        self.pending: set = set()       # running intake jobs (spinner)
        self.told_no_ecg = -1

        self._build()
        self._menus()
        QTimer.singleShot(0, self.load_models)

    # ================================================================ layout
    def _build(self):
        central = QWidget()
        central.setObjectName("central")
        outer = QVBoxLayout(central)
        outer.setContentsMargins(12, 10, 12, 8)
        self.input = InputPanel()
        self.models_panel = ModelPanel()
        self.plots = PlotArea()
        top = QSplitter(Qt.Horizontal)
        top.addWidget(self.input)
        top.addWidget(self.models_panel)
        top.setSizes([1, 1])
        top.setChildrenCollapsible(False)
        top.setHandleWidth(10)
        main = QSplitter(Qt.Vertical)
        main.addWidget(top)
        main.addWidget(self.plots)
        main.setSizes([360, 520])
        main.setChildrenCollapsible(False)
        main.setHandleWidth(10)
        self.large_bar = LargeJobBar()
        self.large_bar.abortClicked.connect(self.abort_large)
        outer.addWidget(self.large_bar)
        outer.addWidget(main)
        self.setCentralWidget(central)
        self.drawer = MetricsDrawer(self.plots.stage)
        self.toasts = ToastHost(central)

        self.input.fileChosen.connect(lambda f, k: self.open_file(f, k))
        self.input.removed.connect(self.remove_input)
        self.models_panel.set_models(self.specs)
        self.models_panel.runAll.connect(lambda: self.run(self.models_panel.selected()))
        self.models_panel.runOne.connect(lambda i: self.run([i]))
        self.models_panel.windowChanged.connect(self.plots.set_window)
        self.models_panel.set_input(None)
        self.plots.showMetrics.connect(self.toggle_metrics)
        self.plots.b_export.clicked.connect(self.export_dialog)
        self.plots.compareClicked.connect(self.compare_dialog)
        self.plots.close_cmp.clicked.connect(self.close_compare)
        self.input.large.toggled.connect(self._large_toggled)
        self.models_panel.selectionChanged.connect(self._large_estimate)
        self.input.separateChanged.connect(self._separate_changed)
        self.plots.optionsChanged.connect(self.redraw)
        self.plots.hover.connect(lambda s: self.s_hover.setText(s))

        sb = self.statusBar()
        self.s_device = QLabel(f"CPU: {devmod.cpu_name()}")
        self.s_engine = QLabel("Models: loading…")
        self.s_hover = QLabel("")
        self.s_cache = QLabel("")
        sb.addWidget(self.s_device)
        sb.addWidget(self.s_engine)
        sb.addWidget(self.s_cache)
        self._cache_label()
        sb.addPermanentWidget(self.s_hover)

    def _menus(self):
        m = self.menuBar()
        f = m.addMenu("&File")
        a = QAction("Open PPG…", self)
        a.setShortcut(QKeySequence(QKeySequence.StandardKey.Open))
        a.triggered.connect(lambda: self._browse("ppg"))
        f.addAction(a)
        a = QAction("Open true ECG…", self, shortcut=QKeySequence("Ctrl+E"))
        a.triggered.connect(lambda: self._browse("ecg"))
        f.addAction(a)
        a = QAction("Run all", self, shortcut=QKeySequence("Ctrl+R"))
        a.triggered.connect(lambda: self.models_panel.run_all.isEnabled() and self.run(self.models_panel.selected()))
        f.addAction(a)
        self.recent_menu = f.addMenu("Recent")
        self.recent_menu.aboutToShow.connect(self._fill_recent)
        f.addSeparator()
        self.a_save = QAction("Save", self, shortcut=QKeySequence(QKeySequence.StandardKey.Save))
        self.a_save.setToolTip("Repeat the last export into the last folder")
        self.a_save.triggered.connect(self.save)
        f.addAction(self.a_save)
        self.a_export = QAction("Save as / Export…", self, shortcut=QKeySequence("Ctrl+Shift+S"))
        self.a_export.triggered.connect(self.export_dialog)
        f.addAction(self.a_export)
        for a in (self.a_save, self.a_export):
            a.setEnabled(False)
        f.addSeparator()
        a = QAction("Exit", self, shortcut=QKeySequence("Ctrl+Q"))
        a.triggered.connect(self.close)
        f.addAction(a)
        s = m.addMenu("&Settings")
        a = QAction(f"Device: automatic ({devmod.describe(self.device)})", self)
        a.setEnabled(False)
        s.addAction(a)
        self.a_keep = QAction("Keep models ready after closing", self, checkable=True,
                              checked=bool(self.settings.get("resident", False)))
        self.a_keep.setToolTip("The engine stays in the system tray with the models loaded (about 3-4 GB of RAM), "
                               "so the next start is instant")
        self.a_keep.toggled.connect(self._keep_toggled)
        s.addAction(self.a_keep)
        from ..engine import resident
        self.a_autostart = QAction("Start the engine with Windows", self, checkable=True,
                                   checked=resident.autostart_on())
        self.a_autostart.setEnabled(self.a_keep.isChecked())
        self.a_autostart.toggled.connect(lambda on: resident.set_autostart(on))
        s.addAction(self.a_autostart)
        s.addSeparator()
        a = QAction("Clear cache…", self)
        a.triggered.connect(self.clear_cache)
        s.addAction(a)
        h = m.addMenu("&Help")
        a = QAction("Read me", self)
        a.triggered.connect(lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(config.ROOT / "README.md"))))
        h.addAction(a)
        a = QAction(f"About {config.APP_NAME}", self)
        a.triggered.connect(self.about)
        h.addAction(a)

    def about(self):
        popup(self, f"{config.APP_NAME} {config.APP_VERSION}",
              "Reconstructs an ECG from a PPG with every installed method, plots them against the PPG and "
              "(optionally) the true ECG, and measures them with the Track 1 scorer of the PPG2ECG thesis.\n\n"
              "This version: all nine methods of the thesis, export, a cache of every run, comparison with an "
              "earlier entry, large files up to 2 h, and a resident engine that keeps the models ready.",
              big=False, dim=False)

    def _browse(self, kind):
        what = "PPG" if kind == "ppg" else "true ECG"
        path, _ = QFileDialog.getOpenFileName(self, f"Open {what} file", "", FILE_FILTER)
        if path:
            self.input.tabs.setCurrentIndex(0 if kind == "ppg" else 1)
            self.open_file(path, kind)

    # drop anywhere in the window -> the open input tab
    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e):
        for u in e.mimeData().urls():
            if u.isLocalFile() and os.path.isfile(u.toLocalFile()):
                kind = "ppg" if self.input.tabs.currentIndex() == 0 else "ecg"
                self.open_file(u.toLocalFile(), kind)
                e.acceptProposedAction()
                return

    # ================================================================ models
    def load_models(self):
        """Models load in the engine process (window stays responsive); each reports when it is ready."""
        dispatcher()                     # created here, in the GUI thread: the engine reports from another
        self.engine = Engine(on_status=lambda st: in_gui(self._model_loaded, st),
                             on_restart=lambda: in_gui(self._engine_restarted),
                             resident=bool(self.settings.get("resident", False)))
        self.engine.load(self.specs, self.device)

    def _engine_restarted(self, _=None):
        self.models = {}
        self.toasts.show("Engine restarted", "A model stopped the engine. It was started again and the models are "
                                             "loading; press Run all once they are ready.")

    def closeEvent(self, e):
        if self.large_job is not None:
            ans = popup(self, "A large file is being reconstructed",
                        "Closing the window stops it and deletes its partial files.",
                        buttons=("Stop it and close", "Keep running"), danger="Stop it and close", big=False)
            if not (ans and ans.startswith("Stop")):
                e.ignore()
                return
            self.engine.cancel(self.large_job[0])
            _keep_awake(False)
        if self.engine is not None:
            keep = bool(self.settings.get("resident", False))
            if keep and not self.engine.resident:
                from ..engine.process import start_resident
                start_resident()                  # ready for the next start
                self.engine.close()
            elif self.engine.resident:
                self.engine.close(stop=not keep)
            else:
                self.engine.close()
        super().closeEvent(e)

    def _keep_toggled(self, on):
        self.settings.set("resident", bool(on))
        self.a_autostart.setEnabled(bool(on))
        if not on and self.a_autostart.isChecked():
            self.a_autostart.setChecked(False)
        self.toasts.show("Keep models ready: " + ("on" if on else "off"),
                         "After you close the window the engine stays in the system tray with the models loaded, so "
                         "the next start is instant. Stop it from its tray icon." if on else
                         "The engine ends with the window.")

    def _model_loaded(self, lm):
        if lm.status == engine.LOADING:
            self.models.pop(lm.spec.id, None)
            self.models_panel.set_status(lm.spec.id, lm.status)
            return
        self.models[lm.spec.id] = lm
        self.models_panel.set_status(lm.spec.id, lm.status, lm.error)
        if lm.status == engine.FAILED:
            self.toasts.show(f"{lm.spec.name} could not load", lm.error[:200])
        if lm.info.get("device"):
            self.models_panel.rows[lm.spec.id].dot.setToolTip(f"Ready on {lm.info['device']}"
                                                              if lm.status == engine.READY else lm.error)
        if lm.info.get("fit_on") and lm.info["fit_on"] != "capnobase":
            self.toasts.show(f"{lm.spec.name}: development weights",
                             f"Its coefficients were fitted on {lm.info['fit_on']}, not CapnoBase, so its numbers "
                             "will not match Track 1. Refit with  setup.bat --zhu --capnobase PATH.")
        on_gpu = [m for m in self.models.values() if m.status == engine.READY and str(m.device).startswith("GPU")]
        self.s_device.setText(devmod.describe("gpu") if on_gpu else f"CPU: {devmod.cpu_name()}")
        ready = sum(m.status == engine.READY for m in self.models.values())
        loading = len(self.specs) - len(self.models)
        self.s_engine.setText(f"Models: {ready} ready" + (f", {loading} loading" if loading else ""))
        if lm.status == engine.READY and self.aligned is not None:
            self.rebuild_plots()
        if self.large_pending and not self.busy:
            QTimer.singleShot(300, self._large_kick)

    # ================================================================ intake
    def _spinner(self):
        if self.pending:
            self.input.spinner.start()
        else:
            self.input.spinner.stop()

    def open_file(self, path, kind, rate=None, column=None, keep_first=False, separate=None):
        if self.busy:
            self.toasts.show("Please wait", "The models are running; drop the file again when they finish.")
            return
        token = object()
        self.pending.add(token)
        QTimer.singleShot(config.SPINNER_DELAY_MS, self._spinner)

        if separate is None:
            separate = bool(self.settings.get("separate", {}).get(os.path.abspath(path), False))

        big = self.large_folder is not None
        lim = dict(limit_s=large.MAX_SECONDS, limit_mb=large.MAX_MB) if big else {}

        def job():
            return intake.prepare(path, kind, self.settings, rate=rate, column=column, keep_first=keep_first,
                                  separate=separate and kind == "ppg", **lim)

        def done(prep):
            self.pending.discard(token)
            self._spinner()
            self._intake_done(kind, prep)

        def failed(e):
            self.pending.discard(token)
            self._spinner()
            self._intake_failed(path, kind, rate, column, keep_first, e)

        start(job, done, failed)

    def _intake_failed(self, path, kind, rate, column, keep_first, e):
        name = os.path.basename(path)
        what = "PPG" if kind == "ppg" else "true ECG"
        if isinstance(e, NeedRate):
            d = RateDialog(self, path)
            if d.exec() and d.rate:
                if d.remember.isChecked():
                    self.settings.remember_folder_rate(os.path.dirname(os.path.abspath(path)), d.rate)
                self.open_file(path, kind, d.rate, column, keep_first)
        elif isinstance(e, NeedColumn):
            col, ok = QInputDialog.getItem(self, "Which column?", f"Which column of {name} holds the {what}?",
                                           [str(c) for c in e.candidates], 0, False)
            if ok and col:
                self.open_file(path, kind, rate, col, keep_first)
        elif isinstance(e, TooLong):
            lim = f"{e.limit / 60:.0f} minutes"
            more = ("Large-file mode takes recordings up to 2 h; this one is longer." if self.large_folder else
                    "For the whole file, turn on large-file mode with ➕ (recordings up to 2 h).")
            ans = popup(self, "Long file",
                        f"This file is {e.seconds / 60:.1f} min long. {more}\n\n"
                        f"Use its first {lim}?", buttons=(f"Use the first {lim}", "Choose another file"))
            if ans and ans.startswith("Use"):
                self.open_file(path, kind, rate, column, True)
        elif isinstance(e, IntakeError):
            popup(self, e.title, e.text)
        else:
            popup(self, "Cannot read file", f"{name}: {type(e).__name__}: {e}")

    def _separate_changed(self, on):
        """The PPG file's rows: separate recordings, or joined into one signal. Read again with the choice."""
        p = self.ppg
        if p is None:
            return
        seps = dict(self.settings.get("separate", {}))
        seps[os.path.abspath(p.path)] = bool(on)
        self.settings.set("separate", seps)
        rate = p.fs_in if p.fs_source.startswith(("you", "your", "remembered")) else None
        self.open_file(p.path, "ppg", rate=rate, keep_first=p.cropped_from is not None, separate=bool(on))

    def _intake_done(self, kind, prep):
        if self.large_folder and prep.seconds > config.MAX_SECONDS + 0.5:
            return self._large_file(kind, prep)
        if kind == "ppg":
            self.large_full = self.large_ecg_full = None
        if kind == "ppg" and self._offer_saved(prep):
            return
        if kind == "ppg":
            if self.ecg_from_ppg_file and self.ecg is not None and self.ppg is not None and self.ecg.path != prep.path:
                self.ecg = None                      # the old PPG file's own ECG no longer belongs
                self.ecg_from_ppg_file = False
                self.input.show_prepared("ecg", None)
            self.ppg = prep
        else:
            self.ecg = prep
            self.ecg_from_ppg_file = False
        self.input.show_prepared(kind, prep)
        self.notify(prep.notices)
        self.inputs_changed()
        if kind == "ppg" and prep.embedded and self.ecg is None:
            name = next(iter(prep.embedded))
            keep = prep.cropped_from is not None

            def emb_done(e):
                if self.ppg is not prep or self.ecg is not None:
                    return
                self.ecg, self.ecg_from_ppg_file = e, True
                self.input.show_prepared("ecg", e)
                self.toasts.show("True ECG found in the same file",
                                 f"Column '{name}' is used as the true ECG. Remove it in the True ECG tab if you "
                                 "do not want errors measured against it.")
                self.notify([n for n in e.notices if n.level != "toast"])
                self.inputs_changed()

            start(lambda: intake.prepare_embedded(prep, name, keep_first=keep), emb_done,
                  lambda ex: self.toasts.show("Second signal not used", f"Column '{name}': {ex}"))

    def _offer_saved(self, prep) -> bool:
        """The same PPG file was run before: offer its saved results. -> True when they were shown."""
        rows = [r for r in self.cache.find(prep.sha256, prep.seconds, bool(prep.segments)) if r["models"]]
        if not rows:
            return False
        r = rows[0]
        when = time.strftime("%d %b %Y, %H:%M", time.localtime(r["used"]))
        n = len(r["models"])
        old = outdated(r, self.specs)
        note = (f"\n\nResults of {', '.join(old)} came from an older version of the model." if old else "")
        ans = popup(self, "Saved results", f"{prep.name} was run before ({when}, {n} model{'s' if n != 1 else ''}"
                    f"{', with a true ECG' if r['ecg_sha'] else ''}).{note}\n\nShow the saved results, or run again?",
                    buttons=("Show the saved results", "Run again"), big=False)
        if ans and ans.startswith("Show"):
            self.open_entry(r["id"])
            return True
        return False

    def open_entry(self, entry_id):
        """Show a cache entry: its inputs, every saved reconstruction and the measurements."""
        if self.busy:
            self.toasts.show("Please wait", "The models are running.")
            return
        try:
            saved = self.cache.load(entry_id)
        except Exception as e:  # noqa: BLE001
            popup(self, "Cannot open the saved entry", f"{type(e).__name__}: {e}")
            return
        self.ppg, self.ecg = saved.ppg, saved.ecg
        self.ecg_from_ppg_file = saved.ecg is not None and saved.ecg.path == saved.ppg.path
        self.input.show_prepared("ppg", saved.ppg)
        self.input.show_prepared("ecg", saved.ecg)
        self.results = {}
        self.inputs_changed(quiet=True)
        self.cache_id = entry_id
        known = {s.id for s in self.specs}
        self.results = {k: v for k, v in saved.results.items() if k in known}
        for mid, r in self.results.items():
            self.models_panel.rows[mid].set_time(r.gen_s)
        self.redraw()
        self._results_available()
        if self.results:
            self.update_drawer()
            if not self.drawer.isVisible():
                self.toggle_metrics()
        old = outdated(saved.meta, self.specs)
        self.toasts.show("Saved results shown", f"{len(self.results)} reconstructions of {saved.ppg.name} from the "
                         "cache. Press Run all to run the models again."
                         + (f" {', '.join(old)}: saved with an older model version." if old else ""))

    def _fill_recent(self):
        m = self.recent_menu
        m.clear()
        rows = self.cache.recent(10)
        if not rows:
            a = m.addAction("No saved entries yet")
            a.setEnabled(False)
            return
        for r in rows:
            when = time.strftime("%d %b %H:%M", time.localtime(r["used"]))
            ecg = " + true ECG" if r["ecg_sha"] else ""
            a = m.addAction(f"{r['ppg_name']}{ecg}  ·  {fmt_duration(r['seconds'] or 0)}  ·  "
                            f"{len(r['models'])} models  ·  {when}")
            a.triggered.connect(lambda _=False, i=r["id"]: self.open_entry(i))

    def clear_cache(self):
        n, size = self.cache.count(), self.cache.size()
        if not n:
            self.toasts.show("Cache is empty", "There are no saved entries.")
            return
        ans = popup(self, "Clear cache", f"Delete all {n} saved entries ({fmt_bytes(size)})? The plots and "
                    "measurements now on screen stay; earlier entries cannot be reopened afterwards.",
                    buttons=("Delete them", "Cancel"), big=False)
        if ans and ans.startswith("Delete"):
            self.cache.clear()
            self.cache_id = None
            self._cache_label()

    def _cache_label(self):
        self.s_cache.setText(f"Cache: {fmt_bytes(self.cache.size())}" if self.cache.ok else "Cache: not available")
        if hasattr(self, "plots"):
            self._compare_available()

    def remove_input(self, kind):
        if self.busy:
            self.toasts.show("Please wait", "The models are running.")
            return
        if kind == "ppg":
            self.ppg = None
            if self.ecg_from_ppg_file:
                self.ecg, self.ecg_from_ppg_file = None, False
                self.input.show_prepared("ecg", None)
        else:
            self.ecg, self.ecg_from_ppg_file = None, False
        self.input.show_prepared(kind, None)
        self.inputs_changed()

    def notify(self, notices):
        for n in notices:
            if n.level == intake.MODAL:
                popup(self, n.title, n.text)
            elif n.level == intake.POPUP:
                popup(self, n.title, n.text, buttons=("Dismiss",), big=False, dim=False)
            else:
                self.toasts.show(n.title, n.text)

    def inputs_changed(self, quiet=False):
        had = bool(self.results) and not quiet
        self.s_hover.setText("")
        self.entry += 1
        self.results = {}
        self.aligned = None
        self.model_src = None
        self.model_segs = None
        self.cache_id = None
        self.align_notes = []
        if self.ppg is not None:
            try:
                p, e, notes = intake.align(self.ppg, self.ecg)
            except IntakeError as ex:
                popup(self, ex.title, ex.text + "\n\nThe true ECG was removed.")
                self.ecg, self.ecg_from_ppg_file = None, False
                self.input.show_prepared("ecg", None)
                p, e, notes = intake.align(self.ppg, None)
            self.notify(notes)
            self.align_notes = list(notes)
            rp = np.array([], int)
            if e is not None:
                from bench import dsp
                rp = dsp.detect_rpeaks(dsp.bandpass(e, config.WORK_FS, 0.5, 40.0, order=2), config.WORK_FS)
            self.aligned = (p, e, intake.aligned_peaks(self.ppg, p), rp)
            self.model_src = intake.model_input(self.ppg, self.ecg if e is not None else None, p)
            self.model_segs = intake.model_segments(self.ppg, self.ecg if e is not None else None, p)
        for r in self.models_panel.rows.values():
            r.time.setText("" if r.status == engine.READY else r.time.text())
        self.models_panel.set_input(None if self.aligned is None else len(self.aligned[0]) / config.WORK_FS)
        self.plots.b_metrics.setEnabled(False)
        self._results_available()
        self._compare_available()
        self.drawer.close_drawer()
        self.rebuild_plots()
        if had and self.aligned is not None:
            self.toasts.show("Inputs changed", "Press Run all to reconstruct the new input.")

    # ================================================================ plots
    def plot_rows(self, saved=None):
        rows = [("ppg", "PPG", theme.PPG)]
        if (saved.ecg is not None) if saved is not None else (self.aligned[1] is not None):
            rows.append(("ecg", "True ECG", theme.INK))
        for s in self.specs:
            lm = self.models.get(s.id)
            if (s.id in saved.results) if saved is not None else (lm is not None and lm.status == engine.READY):
                rows.append((s.id, s.name, theme.BLUE if s.id == "template" else theme.GREY))
        return rows

    def rebuild_plots(self):
        if self.aligned is None:
            self.plots.clear()
            return
        ppg, ecg, _, rp = self.aligned
        self.plots.start = float(self.models_panel.start.value())
        self.plots.length = float(self.models_panel.length.value())
        cmp = None
        if self.compare is not None:
            a2, _, _, title = self._compare_view()
            cmp = (len(a2) / config.WORK_FS, self.plot_rows(self.compare[1]), f"Current: {self.ppg.name}", title)
        self.plots.build(len(ppg) / config.WORK_FS, self.plot_rows(), cmp)
        self.redraw()

    def _ecg_display(self, ecg):
        y = band(ecg, self.plots.a_band.isChecked())
        if self.ecg is not None and self.ecg.inverted:
            y = -y
        return scale(y)

    def _recon_display(self, r):
        y = scale(band(r.pred, self.plots.a_band.isChecked()))
        if self.aligned[1] is not None and self.plots.a_align.isChecked():
            y = shift(y, display_shift(r.vs_true))
        return y

    def redraw(self):
        if self.aligned is None or not self.plots.rows:
            return
        ppg, ecg, _, rp = self.aligned
        self.plots.set_trace("ppg", scale(ppg), (f"preview {len(ppg) / config.WORK_FS:.0f} s" if self.large_full
                                                  else f"{len(ppg) / config.WORK_FS:.0f} s"))
        if ecg is not None:
            self.plots.set_trace("ecg", self._ecg_display(ecg), "")
        for key in self.plots.rows:
            if key in ("ppg", "ecg"):
                continue
            r = self.results.get(key)
            if r is None:
                self.plots.set_trace(key, None, "", "not run yet: press ▶ or Run all")
            else:
                self.plots.set_trace(key, self._recon_display(r), f"{r.gen_s:.2f} s")
        self.plots.set_rpeaks(rp)
        if self.compare is not None and self.plots.rows2:
            a2, b2, rp2, _ = self._compare_view()
            saved = self.compare[1]
            self.plots.set_trace("ppg", scale(a2), f"{len(a2) / config.WORK_FS:.0f} s", side=1)
            if b2 is not None:
                y = band(b2, self.plots.a_band.isChecked())
                self.plots.set_trace("ecg", scale(-y if saved.ecg.inverted else y), "", side=1)
            for key in self.plots.rows2:
                if key in ("ppg", "ecg"):
                    continue
                r = saved.results.get(key)
                if r is None:
                    self.plots.set_trace(key, None, "", "not in this entry", side=1)
                    continue
                y = scale(band(r.pred, self.plots.a_band.isChecked()))
                if b2 is not None and self.plots.a_align.isChecked() and r.vs_true:
                    y = shift(y, display_shift(r.vs_true))
                self.plots.set_trace(key, y, f"{r.gen_s:.2f} s", side=1)
            self.plots.set_rpeaks(rp2, side=1)
        self.plots.set_bounds(intake.segment_bounds_s(self.ppg, self.ecg if ecg is not None else None, ppg)
                              if self.ppg is not None and self.ppg.segments else [])

    # ================================================================ running
    def run(self, ids):
        if self.aligned is None or self.busy:
            return
        if self.large_job is not None:
            self.toasts.show("A large file is being reconstructed", "Models can run again when it finishes or after "
                                                                    "Abort.")
            return
        loading = [self.models_panel.rows[i].spec.name for i in ids
                   if i not in self.models and i in self.models_panel.rows]
        ids = [i for i in ids if i in self.models and self.models[i].status == engine.READY]
        if loading:
            self.toasts.show("Some models are still loading", f"{', '.join(loading)} did not run; press ▶ on "
                                                              "their rows once their dots are green.")
        if not ids:
            return
        ids = engine.run_order(ids, self.specs)          # fast models first, RDDM and PPGFlowECG last
        entry = self.entry
        ppg, ecg, peaks, _ = self.aligned
        src, segs = self.model_src, self.model_segs
        self.busy = True
        self.models_panel.set_busy(True)
        t0 = time.perf_counter()
        models = [self.models[i] for i in ids]

        def job():
            for lm in models:
                in_gui(self._model_started, (entry, lm.spec.id))
                try:
                    r = self.engine.run(lm.spec.id, ppg, peaks, ecg, src=src, segments=segs).result()
                except EngineCrashed as ex:
                    in_gui(self._model_failed, (entry, lm.spec.id, ex))
                    break                                # the engine restarts; the rest would fail too
                except Exception as ex:
                    in_gui(self._model_failed, (entry, lm.spec.id, ex))
                    continue
                in_gui(self._model_result, (entry, r))
            return entry, time.perf_counter() - t0, len(models)

        start(job, self._run_finished, lambda ex: self._run_finished((entry, 0.0, 0), ex))

    def _model_started(self, arg):
        entry, mid = arg
        if entry == self.entry:
            self.models_panel.rows[mid].set_running(True)

    def _model_failed(self, arg):
        entry, mid, ex = arg
        row = self.models_panel.rows[mid]
        row.set_running(False)
        row.time.setText("error")
        if entry == self.entry:
            self.toasts.show(f"{row.spec.name} failed", f"{type(ex).__name__}: {ex}"[:240])

    def _model_result(self, arg):
        entry, r = arg
        row = self.models_panel.rows[r.model_id]
        row.set_running(False)
        if entry != self.entry:
            return
        self.results[r.model_id] = r
        row.set_time(r.gen_s)
        st = self.models.get(r.model_id)
        if st is not None and r.device != st.device:          # an ONNX model fell back from the GPU
            self.toasts.show(f"{row.spec.name} moved to the CPU",
                             f"It could not run on the GPU ({st.device}); it ran on the CPU and will from now on.")
            st.device = r.device
        if r.model_id in self.plots.rows:
            self.plots.set_trace(r.model_id, self._recon_display(r), f"{r.gen_s:.2f} s")
        self.plots.b_metrics.setEnabled(True)
        self._results_available()
        if self.drawer.isVisible():
            self.update_drawer()

    def _run_finished(self, arg, error=None):
        entry, secs, n = arg
        self.busy = False
        self.models_panel.set_busy(False)
        for row in self.models_panel.rows.values():
            row.set_running(False)
        if error is not None:
            popup(self, "Run stopped", f"{type(error).__name__}: {error}")
            return
        if entry != self.entry:
            return
        self.statusBar().showMessage(f"{n} model{'s' if n != 1 else ''} ran in {secs:.2f} s", 6000)
        self.save_to_cache()
        if self.large_pending and self.large_full is not None:
            self._start_whole()
        if self.aligned[1] is None and self.told_no_ecg != entry and self.results:
            self.told_no_ecg = entry
            self.toasts.show("No true ECG given", "Errors against a true ECG are skipped. Add one in the True ECG "
                                                  "tab to see them.")
        if self.results and not self.drawer.isVisible() and n > 1:
            self.toggle_metrics()

    # ================================================================ metrics
    def update_drawer(self):
        order = [s.id for s in self.specs]
        res = [self.results[i] for i in order if i in self.results]
        sub = f"{self.ppg.name} · {fmt_duration(len(self.aligned[0]) / config.WORK_FS)}" if self.ppg else ""
        self.drawer.update_results(res, self.aligned is not None and self.aligned[1] is not None, sub)
        self._compare_drawer()

    def toggle_metrics(self):
        if not self.results:
            return
        self.update_drawer()
        self.drawer.toggle()

    # ================================================================ cache
    def _versions(self):
        return {s.id: s.version for s in self.specs}

    def _notices(self):
        out = []
        for p in (self.ppg, self.ecg):
            if p is not None:
                out += [(n.title, n.text) for n in p.notices]
        out += [(n.title, n.text) for n in self.align_notes]
        return out

    def save_to_cache(self):
        """Every run is saved: the current inputs and all their reconstructions (in the background)."""
        if not self.results or self.ppg is None or not self.cache.ok:
            return
        import uuid
        self.cache_id = self.cache_id or uuid.uuid4().hex[:16]
        entry_id, entry = self.cache_id, self.entry
        args = (self.ppg, self.ecg if self.aligned and self.aligned[1] is not None else None, dict(self.results))
        kw = dict(entry_id=entry_id, notices=self._notices(), versions=self._versions(),
                  device=self.s_device.text())

        def done(_):
            self._cache_label()

        def failed(e):
            self.toasts.show("Not saved to the cache", f"{type(e).__name__}: {e}"[:200])

        start(lambda: self.cache.save(*args, **kw), done, failed)

    # ================================================================ export
    def _results_available(self):
        on = bool(self.results) and self.aligned is not None
        self.plots.b_export.setEnabled(on)
        self.a_export.setEnabled(on)
        self.a_save.setEnabled(on)

    def snapshot(self) -> export.Snapshot:
        ppg, ecg, _, rp = self.aligned
        order = [s.id for s in self.specs]
        start_s = 0.0
        if self.ecg is not None and ecg is not None:
            from ..intake import pipeline
            start_s = max(pipeline._offset(self.ppg, self.ecg), 0) / config.WORK_FS
        return export.Snapshot(
            self.ppg, self.ecg if ecg is not None else None, ppg, ecg, rp,
            [self.results[i] for i in order if i in self.results], start_s=start_s,
            plot_start=self.plots.start, plot_length=self.plots.length, align=self.plots.a_align.isChecked(),
            show_rpeaks=self.plots.a_rpeaks.isChecked(), band=self.plots.a_band.isChecked(),
            notices=self._notices(), device=self.s_device.text(), versions=self._versions(),
            bounds_s=list(self.plots.bounds))

    def export_dialog(self):
        if not self.results or self.aligned is None:
            return
        last = self.settings.get("last_export") or {}
        snap = self.snapshot()
        folder = last.get("folder") or os.path.dirname(os.path.abspath(self.ppg.path)) or os.path.expanduser("~")
        d = ExportDialog(self, export.default_prefix(snap), folder, int(last.get("option", 1)),
                         bool(last.get("rate128", False)), str(self.ppg.fmt or "csv"), float(self.ppg.fs_in))
        if not d.exec():
            return
        option, folder, prefix, rate128 = d.values()
        names = [n for n in export.files_for(option, prefix, snap) if (folder / n).exists()]
        if names:
            ans = popup(self, "Replace files?", f"{len(names)} file(s) with these names already exist in {folder}, "
                        f"for example {names[0]}. Replace them?", buttons=("Replace", "Cancel"), big=False)
            if not (ans and ans.startswith("Replace")):
                return
        self.export_to(option, folder, prefix, rate128)

    def save(self):
        """Ctrl+S: the last export again, into the last folder (the dialog the first time)."""
        last = self.settings.get("last_export")
        if not last or not self.results:
            return self.export_dialog()
        snap = self.snapshot()
        self.export_to(int(last["option"]), last["folder"], export.default_prefix(snap), bool(last.get("rate128")))

    def export_to(self, option, folder, prefix, rate128=False, done_cb=None):
        snap = self.snapshot()
        self.settings.set("last_export", {"option": int(option), "folder": str(folder), "rate128": bool(rate128)})
        self.statusBar().showMessage("Exporting…")

        def done(files):
            self.statusBar().showMessage(f"Exported {len(files)} file{'s' if len(files) != 1 else ''}", 6000)
            self.toasts.show("Exported", f"{len(files)} file{'s' if len(files) != 1 else ''} in the folder "
                             f"'{Path(folder).name or folder}': " + ", ".join(f.name for f in files[:3])
                             + (" …" if len(files) > 3 else ""),
                             action=("Open folder", lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder)))))
            if done_cb:
                done_cb(files)

        def failed(e):
            self.statusBar().clearMessage()
            popup(self, "Export failed", f"{type(e).__name__}: {e}", big=False)

        start(lambda: export.export(snap, option, folder, prefix, rate128), done, failed)

    # ================================================================ large-file mode
    def _large_toggled(self, on):
        if not on:
            if self.large_job is not None:
                self.input.set_large(True)
                self.toasts.show("Large-file mode stays on", "A large file is being reconstructed.")
                return
            self.large_folder = None
            self.input.set_large(False)
            return
        ids = self.models_panel.ticked()
        per_hour = large.estimate_s(3600, ids)
        ans = popup(self, "Large files take a long time",
                    f"On this computer, the {len(ids)} ticked models need about {large.fmt_minutes(per_hour)} per hour "
                    "of recording (measured at setup). The app keeps working until it finishes or you press Abort. "
                    f"You will see plots and measurements for the first {large.PREVIEW_S:.0f} s only; the whole "
                    "recording is saved as reconstructed ECG files. Choose where to save them now.",
                    buttons=("Choose folder and continue", "Cancel"), big=False)
        folder = None
        if ans and ans.startswith("Choose"):
            last = (self.settings.get("last_export") or {}).get("folder") or os.path.expanduser("~")
            folder = QFileDialog.getExistingDirectory(self, "Save the whole-file reconstructions in", last)
        self.large_folder = folder or None
        self.input.set_large(bool(self.large_folder))

    def _large_estimate(self):
        if self.large_full is None or self.large_job is not None:
            return
        est = large.estimate_s(self.large_full.seconds, self.models_panel.ticked())
        self.statusBar().showMessage(f"Whole file ({fmt_duration(self.large_full.seconds)}) with the ticked models: "
                                     f"about {large.fmt_minutes(est)}")

    def _preview(self, prep, seconds):
        n = int(round(seconds * prep.fs_in))
        x = prep.x_in[:n]                       # already upright
        p = intake.from_array(x, prep.fs_in, prep.kind, path=prep.path, name=prep.name, fs_source=prep.fs_source,
                              column=prep.column, fmt=prep.fmt, t0=prep.t0, limit_s=None, sha256=prep.sha256)
        return p

    def _large_file(self, kind, prep):
        """A long file in large-file mode: preview its first minute like a normal file, then reconstruct the whole
        file to disk."""
        if self.large_job is not None:
            self.toasts.show("A large file is being reconstructed", "Drop the next one when it has finished.")
            return
        secs = float(self.settings.get("preview_s", large.PREVIEW_S))
        secs = min(max(secs, large.PREVIEW_RANGE[0]), large.PREVIEW_RANGE[1])
        if kind == "ecg":
            if self.large_full is None:
                popup(self, "Long true ECG", "Drop the long PPG first, then its true ECG.", big=False)
                return
            self.large_ecg_full = prep
            self.ecg, self.ecg_from_ppg_file = self._preview(prep, secs), False
            self.input.show_prepared("ecg", self.ecg)
            self.inputs_changed()
            return
        self.large_full, self.large_ecg_full = prep, None

        def job():
            emb = next(iter(prep.embedded), None)
            ecg_full = intake.prepare_embedded(prep, emb, limit_s=None) if emb else None
            return self._preview(prep, secs), ecg_full, (self._preview(ecg_full, secs) if ecg_full else None)

        def done(res):
            pv, ecg_full, ecg_pv = res
            self.large_ecg_full = ecg_full
            self.ppg, self.ecg, self.ecg_from_ppg_file = pv, ecg_pv, ecg_pv is not None
            self.input.show_prepared("ppg", pv)
            self.input.show_prepared("ecg", ecg_pv)
            self.notify(prep.notices)
            self.inputs_changed()
            est = large.estimate_s(prep.seconds, self.models_panel.ticked())
            self.toasts.show("Large file", f"{prep.name} is {fmt_duration(prep.seconds)} long. Preview: its first "
                             f"{secs:.0f} s, then the whole file is reconstructed into "
                             f"'{Path(self.large_folder).name}' (about {large.fmt_minutes(est)}).", seconds=12)
            self.large_pending = True
            self._large_kick()

        start(job, done, lambda e: popup(self, "Cannot read file", f"{type(e).__name__}: {e}"))

    def _large_kick(self):
        """Run the preview once at least the fast models are ready (then the whole file starts by itself)."""
        if not self.large_pending or self.busy:
            return
        ids = self.models_panel.selected()
        waiting = set(self.models_panel.ticked()) - set(ids)       # ticked models still loading
        if not ids or waiting:
            QTimer.singleShot(500, self._large_kick)
            return
        self.run(ids)

    def _start_whole(self):
        self.large_pending = False
        full = self.large_full
        ids = [i for i in self.models_panel.selected()]
        if full is None or not ids or self.large_folder is None:
            return
        ecg = self.large_ecg_full
        when = time.localtime()
        prefix = f"{Path(full.name).stem}_{time.strftime('%Y-%m-%d', when)}_whole"
        notes = [(n.title, n.text) for n in full.notices]
        kw = dict(x=full.x_in, fs=float(full.fs_in), ecg=None if ecg is None else ecg.x_in,
                  ecg_fs=None if ecg is None else float(ecg.fs_in), out_dir=self.large_folder, prefix=prefix,
                  fmt=str(full.fmt or "csv"), rate128=False, t0=float(full.t0 or 0.0), source_name=full.name,
                  notices=notes)
        speed = large.speeds()
        self.large_w = {i: float(speed.get(i, {}).get("rt_factor") or large.UNKNOWN_RT) for i in ids}
        self.large_frac = {i: 0.0 for i in ids}
        self.large_t0 = time.perf_counter()
        job, fut = self.engine.run_large(ids, on_progress=lambda m, d, t: in_gui(self._large_progress, (m, d, t)),
                                         **kw)
        self.large_job = (job, fut)
        fut.add_done_callback(lambda f: in_gui(self._large_done, f))
        est = large.estimate_s(full.seconds, ids)
        self.large_bar.start(full.name, large.fmt_minutes(est), len(ids))
        for i in ids:
            row = self.models_panel.rows[i]
            row.bar.setRange(0, 1000)
            row.bar.setValue(0)
            row.bar.show()
        _keep_awake(True)

    def _large_progress(self, arg):
        mid, done, total = arg
        if self.large_job is None:
            return
        self.large_frac[mid] = done / max(total, 1e-9)
        row = self.models_panel.rows.get(mid)
        if row is not None:
            row.bar.setValue(int(self.large_frac[mid] * 1000))
        w = self.large_w
        f = sum(w[i] * self.large_frac.get(i, 0.0) for i in w) / max(sum(w.values()), 1e-12)
        el = time.perf_counter() - self.large_t0
        left = el * (1 - f) / f if f > 0.02 else None
        self.large_bar.progress(f, left, row.spec.name if row is not None else "")

    def abort_large(self):
        if self.large_job is None:
            return
        ans = popup(self, "Abort this file?", "All progress on it will be lost.", buttons=("Abort", "Keep running"),
                    danger="Abort", big=False)
        if ans == "Abort" and self.large_job is not None:
            self.engine.cancel(self.large_job[0])
            self.large_bar.stopping()

    def _large_done(self, fut):
        self.large_job = None
        _keep_awake(False)
        self.large_bar.hide()
        for row in self.models_panel.rows.values():
            row.bar.hide()
            row.bar.setRange(0, 0)
        folder = self.large_folder
        try:
            files, sums = fut.result()
        except Exception as e:  # noqa: BLE001
            if "cancelled" in str(e):
                self.toasts.show("Aborted", "The whole-file reconstruction was stopped; its partial files were "
                                            "deleted.")
            else:
                popup(self, "Whole-file reconstruction failed", f"{type(e).__name__}: {e}", big=False)
            return
        failed = [x.model_name for x in sums if x.error]
        self.toasts.show("Whole file reconstructed", f"{len(files)} files in '{Path(folder).name}'"
                         + (f"; {', '.join(failed)} failed (see the TXT file)" if failed else "") + ".",
                         seconds=20, action=("Open folder", lambda: QDesktopServices.openUrl(
                             QUrl.fromLocalFile(str(folder)))))

    # ================================================================ compare with an earlier entry
    def _compare_available(self):
        others = [r for r in self.cache.recent(50) if r["id"] != self.cache_id]
        self.plots.b_compare.setEnabled(bool(others) and self.aligned is not None)
        return others

    def compare_dialog(self):
        if self.compare is not None:
            return self.close_compare()
        others = self._compare_available()
        if not others:
            return
        labels = []
        for r in others:
            when = time.strftime("%d %b %Y %H:%M", time.localtime(r["used"]))
            labels.append(f"{r['ppg_name']}{' + true ECG' if r['ecg_sha'] else ''}  ·  {when}  ·  "
                          f"{fmt_duration(r['seconds'] or 0)}  ·  {len(r['models'])} models")
        item, ok = QInputDialog.getItem(self, "Compare with a previous entry", "Show this entry beside the current one:",
                                        labels, 0, False)
        if ok and item:
            self.show_compare(others[labels.index(item)]["id"])

    def show_compare(self, entry_id):
        try:
            saved = self.cache.load(entry_id, touch=False)
        except Exception as e:  # noqa: BLE001
            popup(self, "Cannot open the saved entry", f"{type(e).__name__}: {e}", big=False)
            return
        self.compare = (entry_id, saved)
        self.plots.b_compare.setToolTip("Close the comparison")
        self.rebuild_plots()
        self._compare_drawer()

    def close_compare(self):
        self.compare = None
        self.plots.b_compare.setToolTip("Compare with a previous entry")
        self.drawer.clear_compare()
        self.rebuild_plots()

    def _compare_view(self):
        """(rows of the earlier entry, its aligned arrays, title) for the plot area."""
        _, saved = self.compare
        a, b, _ = intake.align(saved.ppg, saved.ecg)
        rp = np.array([], int)
        if b is not None:
            from bench import dsp
            rp = dsp.detect_rpeaks(dsp.bandpass(b, config.WORK_FS, 0.5, 40.0, order=2), config.WORK_FS)
        when = time.strftime("%d %b %Y %H:%M", time.localtime((saved.meta or {}).get("used") or time.time()))
        return a, b, rp, f"Earlier: {saved.ppg.name} · {when}"

    def _compare_drawer(self):
        if self.compare is None or not self.results:
            return
        _, saved = self.compare
        order = [s.id for s in self.specs]
        cur = [self.results[i] for i in order if i in self.results]
        other = [saved.results[i] for i in order if i in saved.results]
        both = self.aligned[1] is not None and saved.ecg is not None
        self.drawer.set_compare(cur, other, f"Current: {self.ppg.name}", f"Earlier: {saved.ppg.name}", both)


def _keep_awake(on):
    """Ask Windows not to sleep while a large file is reconstructed."""
    if os.name != "nt":
        return
    import ctypes
    ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
    try:
        ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | (ES_SYSTEM_REQUIRED if on else 0))
    except Exception:  # noqa: BLE001
        pass
