"""Save as / Export...: the four export options, a folder picker and a file-name prefix."""
from __future__ import annotations

from pathlib import Path

from PySide6.QtWidgets import (QButtonGroup, QCheckBox, QDialog, QFileDialog, QFrame, QGridLayout, QHBoxLayout,
                               QLabel, QLineEdit, QPushButton, QRadioButton, QVBoxLayout)

from ..export import OPTIONS

USE = {1: "Slides, quick sharing", 2: "Reports, printing", 3: "A single file to send",
       4: "Using the reconstructions elsewhere"}
DETAIL = {1: "One PNG of the plots at 200 dpi and one TXT file with both tables",
          2: "A vector PDF of the plots and one TXT file with both tables",
          3: "Plots on the first page, the measurements after",
          4: "One file per model, the whole input length, in the input's own format ({fmt}), and one TXT file"}


class ExportDialog(QDialog):
    def __init__(self, parent, prefix, folder, option=1, rate128=False, fmt="csv", fs=125.0):
        super().__init__(parent)
        self.setWindowTitle("Export")
        self.setObjectName("popup")
        self.setModal(True)
        self.setMinimumWidth(560)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(20, 18, 20, 16)
        lay.setSpacing(10)
        head = QLabel("Export this entry")
        head.setObjectName("popupTitle")
        lay.addWidget(head)

        self.group = QButtonGroup(self)
        grid = QGridLayout()
        grid.setHorizontalSpacing(14)
        grid.setVerticalSpacing(2)
        for k, text in OPTIONS.items():
            rb = QRadioButton(f"{k}. {text}")
            self.group.addButton(rb, k)
            d = QLabel(DETAIL[k].format(fmt=fmt.upper()) + f"  ·  {USE[k]}")
            d.setObjectName("small")
            d.setWordWrap(True)
            grid.addWidget(rb, 2 * k, 0)
            grid.addWidget(d, 2 * k + 1, 0)
        lay.addLayout(grid)
        self.rate128 = QCheckBox(f"Write the reconstructions at 128 Hz instead of the file's own {fs:g} Hz")
        self.rate128.setChecked(rate128)
        lay.addWidget(self.rate128)

        line = QFrame()
        line.setFrameShape(QFrame.HLine)
        line.setStyleSheet("color: #e3e6eb;")
        lay.addWidget(line)
        form = QGridLayout()
        form.addWidget(QLabel("Folder"), 0, 0)
        self.folder = QLineEdit(str(folder))
        browse = QPushButton("Browse…")
        browse.clicked.connect(self._browse)
        row = QHBoxLayout()
        row.addWidget(self.folder, 1)
        row.addWidget(browse)
        form.addLayout(row, 0, 1)
        form.addWidget(QLabel("File names start with"), 1, 0)
        self.prefix = QLineEdit(prefix)
        form.addWidget(self.prefix, 1, 1)
        lay.addLayout(form)

        buttons = QHBoxLayout()
        buttons.addStretch(1)
        cancel = QPushButton("Cancel")
        cancel.clicked.connect(self.reject)
        self.ok = QPushButton("Export")
        self.ok.setObjectName("primary")
        self.ok.setDefault(True)
        self.ok.clicked.connect(self._accept)
        buttons.addWidget(cancel)
        buttons.addWidget(self.ok)
        lay.addLayout(buttons)

        self.group.idToggled.connect(lambda *_: self._sync())
        self.group.button(option if option in OPTIONS else 1).setChecked(True)
        self.folder.textChanged.connect(lambda *_: self._sync())
        self.prefix.textChanged.connect(lambda *_: self._sync())
        self._sync()

    def _browse(self):
        d = QFileDialog.getExistingDirectory(self, "Export to folder", self.folder.text())
        if d:
            self.folder.setText(d)

    def _sync(self):
        self.rate128.setEnabled(self.option == 4)
        self.ok.setEnabled(bool(self.folder.text().strip()) and bool(self.prefix.text().strip()))

    def _accept(self):
        if self.ok.isEnabled():
            self.accept()

    @property
    def option(self) -> int:
        return self.group.checkedId()

    def values(self):
        return self.option, Path(self.folder.text().strip()), self.prefix.text().strip(), \
            self.option == 4 and self.rate128.isChecked()
