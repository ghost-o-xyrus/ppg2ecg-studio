"""The resident engine ("Keep models ready"): keeps the models in memory after the window closes.

    pythonw -m studio.engine.resident

Listens on a named pipe (process.address(), with the key in the user's settings folder). Each window that opens
connects to it, so all models are ready at once; when the window closes, the engine stays. A system-tray icon
shows how many models are ready, opens the app, and stops the engine. It holds roughly 3-4 GB of RAM with all
nine models loaded.
"""
from __future__ import annotations

import os
import subprocess
import sys
import threading
from pathlib import Path

from .. import config
from .process import Server, _python_w, address, authkey

STARTUP_NAME = "PPG2ECG Studio engine.lnk"


def startup_shortcut() -> Path | None:
    if sys.platform != "win32":
        return None
    return Path(os.environ.get("APPDATA", "")) / "Microsoft" / "Windows" / "Start Menu" / "Programs" / "Startup" / \
        STARTUP_NAME


def set_autostart(on: bool) -> bool:
    """Start the resident engine with Windows (a shortcut in the user's Startup folder)."""
    lnk = startup_shortcut()
    if lnk is None:
        return False
    if not on:
        lnk.unlink(missing_ok=True)
        return True
    ps = r"""
$s = New-Object -ComObject WScript.Shell
$l = $s.CreateShortcut('%s')
$l.TargetPath = '%s'
$l.Arguments = '-m studio.engine.resident'
$l.WorkingDirectory = '%s'
$l.Description = 'Keeps the PPG2ECG Studio models ready'
$l.Save()
""" % (str(lnk).replace("'", "''"), _python_w().replace("'", "''"), str(config.ROOT).replace("'", "''"))
    r = subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", ps],
                       capture_output=True)
    return r.returncode == 0


def autostart_on() -> bool:
    lnk = startup_shortcut()
    return bool(lnk and lnk.exists())


def _listen(server: Server, stop):
    from multiprocessing.connection import Listener
    try:
        listener = Listener(address(), authkey=authkey())
    except OSError:                                  # another resident engine already owns the pipe
        stop()
        return
    while True:
        try:
            conn = listener.accept()
        except Exception:  # noqa: BLE001 - a client that failed authentication; keep listening
            continue
        why = server.handle(conn)
        try:
            conn.close()
        except OSError:
            pass
        if why == "stop":
            stop()
            return


def main():
    from PySide6.QtCore import QObject, Qt, Signal
    from PySide6.QtGui import QAction, QColor, QIcon, QPainter, QPixmap
    from PySide6.QtWidgets import QApplication, QMenu, QSystemTrayIcon

    app = QApplication(sys.argv[:1])
    app.setQuitOnLastWindowClosed(False)

    class Bridge(QObject):
        changed = Signal()
        quit = Signal()

    bridge = Bridge()
    server = Server(on_change=bridge.changed.emit)
    threading.Thread(target=_listen, args=(server, bridge.quit.emit), daemon=True).start()

    pm = QPixmap(32, 32)
    pm.fill(Qt.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.Antialiasing)
    p.setBrush(QColor("#2f6fd1"))
    p.setPen(Qt.NoPen)
    p.drawRoundedRect(1, 1, 30, 30, 7, 7)
    p.end()
    tray = QSystemTrayIcon(QIcon(pm))
    menu = QMenu()
    status = QAction("Loading models…")
    status.setEnabled(False)
    menu.addAction(status)
    menu.addSeparator()
    open_app = QAction(f"Open {config.APP_NAME}")
    open_app.triggered.connect(lambda: subprocess.Popen([_python_w(), "-m", "studio"], cwd=str(config.ROOT)))
    menu.addAction(open_app)
    stop = QAction("Stop the engine (frees the memory)")
    stop.triggered.connect(lambda: os._exit(0))
    menu.addAction(stop)
    tray.setContextMenu(menu)

    def refresh():
        n = server.ready_count()
        text = f"{config.APP_NAME} engine: {n} model{'s' if n != 1 else ''} ready"
        status.setText(text)
        tray.setToolTip(text)

    bridge.changed.connect(refresh)
    bridge.quit.connect(lambda: os._exit(0))
    refresh()
    tray.show()
    app.exec()
    os._exit(0)


if __name__ == "__main__":
    main()
