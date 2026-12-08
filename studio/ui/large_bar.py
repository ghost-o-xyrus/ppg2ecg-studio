"""The strip shown while a large file is reconstructed: overall progress, time left, and a red Abort button."""
from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QProgressBar, QPushButton, QVBoxLayout

from ..large import fmt_minutes
from . import theme


class LargeJobBar(QFrame):
    abortClicked = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("panel")
        self.setStyleSheet(f"QFrame#panel {{ border-left: 4px solid {theme.ORANGE}; }}")
        lay = QHBoxLayout(self)
        lay.setContentsMargins(14, 8, 10, 8)
        col = QVBoxLayout()
        self.title = QLabel("")
        self.title.setStyleSheet("font-weight: 600;")
        self.detail = QLabel("")
        self.detail.setObjectName("muted")
        self.bar = QProgressBar()
        self.bar.setRange(0, 1000)
        self.bar.setTextVisible(False)
        self.bar.setFixedHeight(10)
        col.addWidget(self.title)
        col.addWidget(self.bar)
        col.addWidget(self.detail)
        self.abort = QPushButton("Abort")
        self.abort.setObjectName("danger")
        self.abort.setMinimumSize(110, 40)
        self.abort.setToolTip("Stop reconstructing this file; its partial files are deleted")
        self.abort.clicked.connect(self.abortClicked.emit)
        lay.addLayout(col, 1)
        lay.addWidget(self.abort, 0, Qt.AlignVCenter)
        self.hide()

    def start(self, name, minutes_text, n_models):
        self.title.setText(f"Reconstructing the whole file: {name}")
        self.detail.setText(f"{n_models} models · about {minutes_text} · the files are written as each 5-min "
                            "part finishes")
        self.bar.setValue(0)
        self.abort.setEnabled(True)
        self.show()

    def progress(self, frac, left_s, current=""):
        self.bar.setValue(int(round(max(0.0, min(1.0, frac)) * 1000)))
        left = f"about {fmt_minutes(left_s)} left" if left_s is not None else "estimating the time left…"
        self.detail.setText(f"{frac * 100:.0f} % · {left}" + (f" · now: {current}" if current else ""))

    def stopping(self):
        self.abort.setEnabled(False)
        self.detail.setText("Stopping after the current part…")
