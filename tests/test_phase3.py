"""Cache, exports and separate recordings (version 0.3)."""
from pathlib import Path

import numpy as np
import pytest

from studio import config, engine, export, intake
from studio.cache import Cache, outdated

EX = Path(__file__).resolve().parents[1] / "examples"


def _run(prep, ecg=None, ids=("template",)):
    a, b, _ = intake.align(prep, ecg)
    specs = {s.id: s for s in engine.discover()}
    src, segs = intake.model_input(prep, ecg, a), intake.model_segments(prep, ecg, a)
    res = {i: engine.run_model(engine.load_model(specs[i]), a, intake.aligned_peaks(prep, a), b, src=src,
                               segments=segs) for i in ids}
    return a, b, res


@pytest.fixture(scope="module")
def entry():
    p = intake.prepare(EX / "bidmc_45_ppg_ecg_90s.npz", "ppg")
    e = intake.prepare_embedded(p, "ecg")
    a, b, res = _run(p, e, ("template", "zhu_dct"))
    return p, e, a, b, res


# ---------------------------------------------------------------- cache
def test_cache_round_trip_and_adding_a_model(tmp_path, entry):
    p, e, a, b, res = entry
    c = Cache(tmp_path)
    eid = c.save(p, e, {"template": res["template"]}, notices=[("Few beats", "x")], versions={"template": "1.0"})
    assert c.save(p, e, {"zhu_dct": res["zhu_dct"]}, entry_id=eid, versions={"zhu_dct": "1.0"}) == eid
    s = c.load(eid)
    assert set(s.results) == {"template", "zhu_dct"} and s.notices == [("Few beats", "x")]
    assert s.meta["versions"] == {"template": "1.0", "zhu_dct": "1.0"}
    assert np.allclose(s.results["zhu_dct"].pred, res["zhu_dct"].pred, atol=1e-5)
    got, want = s.results["template"].vs_true, res["template"].vs_true
    assert got.keys() == want.keys()
    assert all(got[k] == want[k] or (got[k] != got[k] and want[k] != want[k]) for k in want)   # NaN == NaN
    a2, b2, _ = intake.align(s.ppg, s.ecg)                       # the inputs come back exactly
    assert np.array_equal(a2, a) and np.array_equal(b2, b) and s.ppg.sha256 == p.sha256
    assert [r["id"] for r in c.find(p.sha256, p.seconds)] == [eid]
    assert c.find(p.sha256, p.seconds + 30) == [] and c.find("0" * 64) == []
    assert [r["id"] for r in c.recent()] == [eid] and c.count() == 1 and c.size() > 0


def test_cache_cap_removes_the_oldest_and_clear_empties_it(tmp_path, entry):
    p, e, a, b, res = entry
    c = Cache(tmp_path, cap_bytes=1)                             # smaller than one entry: only the newest stays
    first = c.save(p, e, res)
    second = c.save(p, None, res)
    assert [r["id"] for r in c.recent()] == [second] and not (tmp_path / f"{first}.npz").exists()
    c.clear()
    assert c.count() == 0 and not list(tmp_path.glob("*.npz"))


def test_outdated_model_versions_are_named():
    specs = engine.discover()
    t = next(s for s in specs if s.id == "template")
    assert outdated({"versions": {"template": t.version}}, specs) == []
    assert outdated({"versions": {"template": "0.0-old"}}, specs) == [t.name]


def test_broken_cache_folder_does_not_stop_the_app(tmp_path):
    f = tmp_path / "file"
    f.write_text("not a folder")
    c = Cache(f / "cache")
    assert not c.ok and c.recent() == [] and c.size() == 0 and c.save(None, None, {}) is None


# ---------------------------------------------------------------- export
def _snap(p, e, a, b, res):
    from bench import dsp
    rp = dsp.detect_rpeaks(dsp.bandpass(b, 128, 0.5, 40, order=2), 128) if b is not None else np.array([], int)
    return export.Snapshot(p, e, a, b, rp, list(res.values()), notices=[("PPG flipped", "x")], device="CPU",
                           versions={"template": "1.0", "zhu_dct": "1.0"})


@pytest.mark.parametrize("option", [1, 2, 3, 4])
def test_every_export_option_writes_its_files(tmp_path, entry, option):
    snap = _snap(*entry)
    files = export.export(snap, option, tmp_path, "t")
    assert sorted(f.name for f in files) == sorted(export.files_for(option, "t", snap))
    assert all(f.stat().st_size > 0 for f in files)
    if option == 1:
        from PIL import Image
        with Image.open(files[0]) as im:
            assert im.info.get("dpi", (0,))[0] == pytest.approx(200, abs=1)
    if option in (2, 3):
        assert files[0].read_bytes()[:4] == b"%PDF"


def test_measurements_txt(entry):
    txt = export.report_txt(_snap(*entry))
    p = entry[0]
    for want in (config.APP_VERSION, p.name, p.sha256, "125 Hz", "Model comparison", "Errors vs true ECG",
                 "Template baseline: version 1.0", "Warnings shown:", "PPG flipped"):
        assert want in txt
    p2, _, a2, _, res2 = entry[0], None, entry[2], None, {"template": entry[4]["template"]}
    txt2 = export.report_txt(_snap(p2, None, a2, None, res2))
    assert export.NO_ECG in txt2


def test_reconstructions_in_the_input_format_and_rate(tmp_path, entry):
    p, e, a, b, res = entry                                     # NPZ in
    snap = _snap(p, e, a, b, res)
    f = export.export(snap, 4, tmp_path, "n")[0]
    with np.load(f) as z:
        assert f.suffix == ".npz" and float(z["fs"]) == 125.0
        assert len(z["ecg"]) == pytest.approx(p.seconds * 125, abs=2)
    f = export.export(snap, 4, tmp_path / "r", "n", rate128=True)[0]
    with np.load(f) as z:
        assert float(z["fs"]) == 128.0 and len(z["ecg"]) == len(a)

    q = intake.prepare(EX / "bidmc_09_ppg_15s.csv", "ppg")       # CSV in -> CSV with time and ECG
    qa, _, qres = _run(q)
    f = export.export(_snap(q, None, qa, None, qres), 4, tmp_path / "c", "c")[0]
    rows = np.loadtxt(f, delimiter=",", skiprows=2)
    assert f.suffix == ".csv" and rows.shape == (pytest.approx(15 * 125, abs=2), 2)
    assert rows[1, 0] - rows[0, 0] == pytest.approx(1 / 125)

    q = intake.prepare(EX / "bidmc_16_ppg_windows_4s_125Hz.npy", "ppg", separate=True)   # rows in -> rows out
    qa, _, qres = _run(q)
    f = export.export(_snap(q, None, qa, None, qres), 4, tmp_path / "w", "w")[0]
    assert np.load(f).shape == q.windows_shape


def test_figure_window_and_rows(entry):
    snap = _snap(*entry)
    snap.plot_start, snap.plot_length = 30.0, 5.0
    fig = export.figure(snap)
    axes = fig.get_axes()
    assert len(axes) == 2 + len(snap.results)                  # PPG, true ECG, each model
    assert axes[-1].get_xlim() == pytest.approx((30.0, 35.0))


# ---------------------------------------------------------------- separate recordings
def test_rows_as_separate_recordings():
    f = EX / "bidmc_16_ppg_windows_4s_125Hz.npy"
    joined = intake.prepare(f, "ppg")
    sep = intake.prepare(f, "ppg", separate=True)
    assert joined.segments is None and len(sep.segments) == 30 and sep.segments128[1] == (512, 1024)
    assert "Separate recordings" in {n.title for n in sep.notices}
    a, _, _ = intake.align(sep, None)
    assert intake.segment_bounds_s(sep, None, a)[:2] == [4.0, 8.0]
    _, _, rs = _run(sep)
    _, _, rj = _run(joined)
    assert len(rs["template"].pred) == len(rj["template"].pred) == len(a)
    assert rs["template"].n_windows == 30                      # one window per 4-s recording (template: 10 s)
    assert not np.allclose(rs["template"].pred, rj["template"].pred)


def test_separate_recordings_follow_a_crop():
    x = np.tile(np.sin(2 * np.pi * 1.2 * np.arange(int(40 * 125)) / 125), (4, 1))      # 4 rows of 40 s
    p = intake.from_array(x, 125.0, "ppg", name="rows.npy", keep_first=True, separate=True)
    assert p.cropped_from == pytest.approx(160) and p.seconds == pytest.approx(120)
    assert p.segments == [(0, 5000), (5000, 10000), (10000, 15000)]


def test_one_recording_keeps_every_output_sample():
    """Regression: the output of one continuous recording is the runner's own output, not cut to a length
    computed from the rate and padded with zeros (a zero at the end changed the last window's metrics)."""
    from bench.record import Record
    from bench.runner import run_record
    lm = engine.load_model(next(s for s in engine.discover() if s.id == "template"))
    fs = 125.0
    t = np.arange(60001) / fs
    x = np.sin(2 * np.pi * 1.3 * t) ** 3
    from bench import dsp
    x128 = dsp.resample(x, fs, config.WORK_FS)
    pred, *_ = engine.reconstruct(lm, x128, src=(x, fs))
    ref = run_record(lm.adapter, Record("s", "e", x, fs, x, fs), eval_fs=config.WORK_FS, overlap=0.5).pred
    n = min(len(ref), len(x128))
    assert len(pred) == len(x128) and np.array_equal(pred[:n], ref[:n])
    assert pred[-1] != 0.0 or ref[n - 1] == 0.0


def test_cache_releases_its_index_file(tmp_path, entry):
    """Regression: every SQLite connection is closed, so the cache folder can be deleted at once (Windows locks
    open files)."""
    import shutil
    p, e, a, b, res = entry
    c = Cache(tmp_path / "c")
    eid = c.save(p, e, res)
    c.load(eid)
    c.recent()
    c.find(p.sha256)
    shutil.rmtree(tmp_path / "c")
    assert not (tmp_path / "c").exists()
