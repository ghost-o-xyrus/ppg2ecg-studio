"""Cache of every run: %LOCALAPPDATA%\\PPG2ECG Studio\\cache\\ holds a small SQLite index (index.sqlite) and one
.npz file per entry with the converted inputs, every model's full reconstruction and the metrics.

An entry is one set of inputs (PPG, optional true ECG); running more models on the same inputs adds to it.
Index fields: entry id, dates, file names, SHA-256 of each input file, sampling rates, durations, models run,
model and app versions, seeds, device, size. The cache is capped (2 GB by default); the entries used longest
ago are removed first.
"""
from __future__ import annotations

import dataclasses
import json
import sqlite3
import threading
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .. import config

CAP_BYTES = 2 * 1024 ** 3
SCHEMA = """CREATE TABLE IF NOT EXISTS entries (
    id TEXT PRIMARY KEY, created REAL, used REAL,
    ppg_name TEXT, ppg_path TEXT, ppg_sha TEXT, ppg_fs REAL,
    ecg_name TEXT, ecg_path TEXT, ecg_sha TEXT, ecg_fs REAL,
    seconds REAL, cropped REAL, separate INTEGER,
    models TEXT, versions TEXT, seeds TEXT, device TEXT, app_version TEXT, bytes INTEGER)"""
_ARRAYS = ("x", "peaks", "x_in")
_SKIP = ("embedded", "notices")


def default_root() -> Path:
    r"""%LOCALAPPDATA%\PPG2ECG Studio\cache; PPG2ECG_STUDIO_CACHE overrides it (the tests use a temporary one)."""
    import os
    return Path(os.environ.get("PPG2ECG_STUDIO_CACHE") or config.user_dir() / "cache")


@dataclass
class Saved:
    """One cache entry, ready to be shown again."""
    meta: dict
    ppg: object                       # intake.Prepared
    ecg: object | None
    results: dict                     # model id -> engine.Result
    notices: list = field(default_factory=list)   # [(title, text)] shown while it was made


def _jsonable(v):
    if isinstance(v, (np.floating,)):
        return float(v)
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, np.bool_):
        return bool(v)
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, (tuple, set)):
        return list(v)
    if isinstance(v, Path):
        return str(v)
    raise TypeError(type(v).__name__)


def _dumps(obj):
    return json.dumps(obj, default=_jsonable)


def _prep_out(prep, tag, arrays):
    d = {}
    for f in dataclasses.fields(prep):
        if f.name in _SKIP:
            continue
        v = getattr(prep, f.name)
        if f.name in _ARRAYS:
            if v is not None:
                arrays[f"{tag}_{f.name}"] = np.asarray(v)
            continue
        d[f.name] = v
    return d


def _prep_in(d, tag, z):
    from ..intake import Prepared
    kw = dict(d)
    for k in _ARRAYS:
        key = f"{tag}_{k}"
        kw[k] = np.asarray(z[key]) if key in z.files else None
    if kw.get("windows_shape") is not None:
        kw["windows_shape"] = tuple(kw["windows_shape"])
    for k in ("segments", "segments128"):
        if kw.get(k) is not None:
            kw[k] = [tuple(s) for s in kw[k]]
    kw["peaks"] = np.asarray(kw["peaks"] if kw["peaks"] is not None else [], int)
    names = {f.name for f in dataclasses.fields(Prepared)}
    return Prepared(**{k: v for k, v in kw.items() if k in names})


class Cache:
    def __init__(self, root: Path | None = None, cap_bytes: int = CAP_BYTES):
        self.root = Path(root) if root else default_root()
        self.cap = int(cap_bytes)
        self._lock = threading.Lock()
        self.ok = True
        try:
            self.root.mkdir(parents=True, exist_ok=True)
            with self._db() as db:
                db.execute(SCHEMA)
        except (OSError, sqlite3.Error):
            self.ok = False             # a broken cache must never stop the app

    @contextmanager
    def _db(self):
        """One connection per operation, committed and closed at the end (an open connection keeps the index
        file locked on Windows)."""
        db = sqlite3.connect(self.root / "index.sqlite", timeout=10)
        db.row_factory = sqlite3.Row
        try:
            with db:
                yield db
        finally:
            db.close()

    def _file(self, entry_id) -> Path:
        return self.root / f"{entry_id}.npz"

    # ------------------------------------------------------------ write
    def save(self, ppg, ecg, results: dict, *, entry_id=None, notices=(), versions=None, device="") -> str | None:
        """Write (or rewrite) one entry; returns its id. Results already in the entry and not in `results`
        are kept, so running one more model later adds to it."""
        if not self.ok or ppg is None:
            return None
        with self._lock:
            entry_id = entry_id or uuid.uuid4().hex[:16]
            old, old_notes = {}, []
            if self._file(entry_id).exists():
                try:
                    prev = self.load(entry_id, touch=False)
                    old, old_notes = prev.results, prev.notices
                except Exception:  # noqa: BLE001 - an unreadable old entry is simply replaced
                    pass
            allres = {**old, **results}
            notes = list(dict.fromkeys([tuple(n) for n in old_notes] + [tuple(n) for n in notices]))
            arrays = {}
            meta = {"ppg": _prep_out(ppg, "ppg", arrays), "ecg": _prep_out(ecg, "ecg", arrays) if ecg else None,
                    "notices": [list(n) for n in notes], "results": {}}
            for mid, r in allres.items():
                arrays[f"pred__{mid}"] = np.asarray(r.pred, np.float32)
                d = {f.name: getattr(r, f.name) for f in dataclasses.fields(r) if f.name != "pred"}
                meta["results"][mid] = d
            arrays["meta"] = np.array(_dumps(meta))
            tmp = self.root / f"{entry_id}.tmp.npz"
            np.savez_compressed(tmp, **arrays)
            tmp.replace(self._file(entry_id))
            size = self._file(entry_id).stat().st_size
            versions = dict(versions or {})
            seeds = {m: r.seed for m, r in allres.items() if r.seed is not None}
            now = time.time()
            with self._db() as db:
                row = db.execute("SELECT created, versions FROM entries WHERE id=?", (entry_id,)).fetchone()
                created = row["created"] if row else now
                if row:                                 # keep the versions of results run earlier
                    versions = {**json.loads(row["versions"] or "{}"), **versions}
                db.execute("INSERT OR REPLACE INTO entries VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", (
                    entry_id, created, now, ppg.name, ppg.path, ppg.sha256, ppg.fs_in,
                    ecg.name if ecg else None, ecg.path if ecg else None, ecg.sha256 if ecg else None,
                    ecg.fs_in if ecg else None, ppg.seconds, ppg.cropped_from, int(bool(ppg.segments)),
                    _dumps(sorted(allres)), _dumps(versions), _dumps(seeds), device, config.APP_VERSION, size))
            self._enforce_cap(keep=entry_id)
            return entry_id

    def _enforce_cap(self, keep=None):
        with self._db() as db:
            rows = db.execute("SELECT id, bytes FROM entries ORDER BY used DESC").fetchall()
            total = 0
            for r in rows:
                total += r["bytes"] or 0
                if total > self.cap and r["id"] != keep:
                    self._file(r["id"]).unlink(missing_ok=True)
                    db.execute("DELETE FROM entries WHERE id=?", (r["id"],))

    # ------------------------------------------------------------ read
    def load(self, entry_id, touch=True) -> Saved:
        from ..engine import Result
        with np.load(self._file(entry_id), allow_pickle=False) as z:
            meta = json.loads(str(z["meta"]))
            ppg = _prep_in(meta["ppg"], "ppg", z)
            ecg = _prep_in(meta["ecg"], "ecg", z) if meta.get("ecg") else None
            names = {f.name for f in dataclasses.fields(Result)}
            results = {}
            for mid, d in meta["results"].items():
                kw = {k: v for k, v in d.items() if k in names}
                results[mid] = Result(pred=np.asarray(z[f"pred__{mid}"], float), **kw)
        row = self.row(entry_id) or {}
        if touch and self.ok:
            with self._db() as db:
                db.execute("UPDATE entries SET used=? WHERE id=?", (time.time(), entry_id))
        return Saved(row, ppg, ecg, results, [tuple(n) for n in meta.get("notices", [])])

    def row(self, entry_id) -> dict | None:
        if not self.ok:
            return None
        with self._db() as db:
            r = db.execute("SELECT * FROM entries WHERE id=?", (entry_id,)).fetchone()
        return self._decode(r) if r else None

    @staticmethod
    def _decode(r) -> dict:
        d = dict(r)
        for k in ("models", "versions", "seeds"):
            d[k] = json.loads(d[k] or ("[]" if k == "models" else "{}"))
        return d

    def find(self, ppg_sha: str, seconds: float | None = None, separate: bool | None = None) -> list[dict]:
        """Entries made from the same PPG file (same SHA-256, and the same length and layout when given),
        newest first."""
        if not self.ok or not ppg_sha:
            return []
        with self._db() as db:
            rows = db.execute("SELECT * FROM entries WHERE ppg_sha=? ORDER BY used DESC", (ppg_sha,)).fetchall()
        out = []
        for r in rows:
            d = self._decode(r)
            if seconds is not None and abs((d["seconds"] or 0) - seconds) > 0.5:
                continue
            if separate is not None and bool(d["separate"]) != bool(separate):
                continue
            if self._file(d["id"]).exists():
                out.append(d)
        return out

    def recent(self, n=10) -> list[dict]:
        if not self.ok:
            return []
        with self._db() as db:
            rows = db.execute("SELECT * FROM entries ORDER BY used DESC LIMIT ?", (n,)).fetchall()
        return [self._decode(r) for r in rows if self._file(r["id"]).exists()]

    def size(self) -> int:
        if not self.ok:
            return 0
        with self._db() as db:
            return int(db.execute("SELECT COALESCE(SUM(bytes), 0) FROM entries").fetchone()[0])

    def count(self) -> int:
        if not self.ok:
            return 0
        with self._db() as db:
            return int(db.execute("SELECT COUNT(*) FROM entries").fetchone()[0])

    def clear(self):
        with self._lock:
            for f in self.root.glob("*.npz"):
                f.unlink(missing_ok=True)
            if self.ok:
                with self._db() as db:
                    db.execute("DELETE FROM entries")


def outdated(row: dict, specs) -> list[str]:
    """Names of models whose saved results came from another version than the one installed now."""
    by_id = {s.id: s for s in specs}
    return [by_id[m].name for m, v in (row.get("versions") or {}).items() if m in by_id and str(v) != by_id[m].version]


def fmt_bytes(n: int) -> str:
    for unit in ("B", "kB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.0f} {unit}" if unit in ("B", "kB") else f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} GB"
