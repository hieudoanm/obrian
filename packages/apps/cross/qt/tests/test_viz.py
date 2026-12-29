"""Tests for the Visualization Studio core + controller."""

from __future__ import annotations

import json
import zipfile

import numpy as np

from obrian_desktop.controllers.studio import StudioController
from obrian_desktop.core.viz import visualize


def _png_ok(b64: str) -> bool:
    import base64

    raw = base64.b64decode(b64)
    return raw.startswith(b"\x89PNG")


def test_visualize_missing_and_unsupported(tmp_path):
    rep = visualize(tmp_path / "nope.npy")
    assert not rep["ok"] and "not found" in rep["error"]
    bad = tmp_path / "x.txt"
    bad.write_text("hi")
    rep = visualize(bad)
    assert not rep["ok"] and "Nothing to visualise" in rep["error"]


def test_visualize_npy(tmp_path):
    p = tmp_path / "arr.npy"
    np.save(p, np.linspace(0, 1, 500))
    rep = visualize(p)
    assert rep["ok"] and rep["kind"] == "array"
    assert rep["figures"] and _png_ok(rep["figures"][0]["png_b64"])


def test_visualize_npz_multi(tmp_path):
    p = tmp_path / "multi.npz"
    np.savez(p, a=np.zeros((8, 8)), b=np.arange(100.0))
    rep = visualize(p)
    assert rep["ok"] and rep["count"] == 2
    titles = {f["title"] for f in rep["figures"]}
    assert {"a", "b"} <= titles  # 2-D 'a' also yields an embedding figure


def test_visualize_result_bundle(tmp_path):
    from obrian import BrainResult

    res = BrainResult(
        model="fake",
        model_version="1",
        task="encode",
        output={"emb": np.zeros((4, 8), dtype=np.float32)},
        metadata={},
        provenance=None,
    )
    p = res.save(tmp_path / "out.obrian")
    rep = visualize(p, sdk=_Sdk())
    assert rep["ok"] and rep["kind"] == "result" and rep["model"] == "fake"
    assert rep["figures"] and _png_ok(rep["figures"][0]["png_b64"])


def test_visualize_bundle_needs_sdk(tmp_path):
    from obrian import BrainResult

    res = BrainResult(
        model="m", model_version="1", task="t", output=np.zeros(4), metadata={}, provenance=None
    )
    p = res.save(tmp_path / "r.obrian")
    rep = visualize(p)
    assert not rep["ok"] and "SDK" in rep["error"]


def test_visualize_signal_npy(tmp_path):
    p = tmp_path / "sig.npy"
    np.save(p, np.random.default_rng(0).standard_normal((4, 2048)).astype(np.float32))
    (tmp_path / "sig.npy.json").write_text(json.dumps({"sampling_rate": 256.0}))
    rep = visualize(p)
    assert rep["ok"] and rep["kind"] == "signal"
    assert rep["channels"] == 4 and _png_ok(rep["figures"][0]["png_b64"])


def test_visualize_corrupt_obrian(tmp_path):
    p = tmp_path / "bad.obrian"
    with zipfile.ZipFile(p, "w") as zf:
        zf.writestr("result.json", "not json")
    rep = visualize(p, sdk=_Sdk())
    assert not rep["ok"]


class _Sdk:
    """Delegates to the real DesktopSDK static bundle helpers."""

    def load_bundle(self, path):
        from obrian_desktop.core.sdk import DesktopSDK

        return DesktopSDK.load_bundle(path)

    def result_arrays(self, result):
        from obrian_desktop.core.sdk import DesktopSDK

        return DesktopSDK.result_arrays(result)

    def benchmark_figures(self, result):
        from obrian_desktop.core.sdk import DesktopSDK

        return DesktopSDK.benchmark_figures(result)


# -- controller -----------------------------------------------------------------


def test_studio_controller(ctx, tmp_path, qapp):
    p = tmp_path / "arr.npy"
    np.save(p, np.arange(100.0))
    ctx.state.add_recording(p)
    ctl = StudioController(ctx)
    ctl.refresh()
    assert any(f["path"] == str(p) for f in ctl.files)
    errors = []
    ctl.errorOccurred.connect(errors.append)
    ctl.selectFile(str(p))
    deadline = __import__("time").time() + 10
    while ctl.busy and __import__("time").time() < deadline:
        qapp.processEvents()
        __import__("time").sleep(0.01)
    qapp.processEvents()
    assert ctl.figures and ctl.figures[0]["png_b64"]
    assert ctl.info.get("kind") == "array"


def test_studio_render_error(ctx, qapp):
    ctl = StudioController(ctx)
    errors = []
    ctl.errorOccurred.connect(errors.append)
    ctl.render(str(ctx.state.root_dir / "nope.xyz"))
    import time

    deadline = time.time() + 10
    while ctl.busy and time.time() < deadline:
        qapp.processEvents()
        time.sleep(0.01)
    qapp.processEvents()
    assert errors and ctl.info.get("error")


# -- M4: spectral, embeddings, overlays, interactive viewer ----------------------


def _signal_npy(tmp_path):
    import json as _json

    p = tmp_path / "sig.npy"
    sfreq, n = 128.0, 4096
    t = np.arange(n) / sfreq
    data = np.stack([np.sin(2 * np.pi * 5 * t), np.sin(2 * np.pi * 20 * t)]).astype(np.float32)
    np.save(p, data)
    (tmp_path / "sig.npy.json").write_text(
        _json.dumps(
            {
                "sampling_rate": sfreq,
                "channel_names": ["C1", "C2"],
                "events": [{"onset_s": 5.0, "duration_s": 0.5, "description": "cue"}],
            }
        )
    )
    return p


def test_signal_figures_include_spectral_overlay_events(tmp_path):
    rep = visualize(_signal_npy(tmp_path))
    assert rep["ok"] and rep["kind"] == "signal"
    titles = [f["title"] for f in rep["figures"]]
    assert "Waveform" in titles and "Overlay" in titles
    assert any("Spectrum" in t for t in titles)
    for f in rep["figures"]:
        assert _png_ok(f["png_b64"])
    assert rep["events"] >= 1 and rep["channels"] == 2


def test_embedding_figures(tmp_path):
    p = tmp_path / "emb.npz"
    rng = np.random.default_rng(0)
    np.savez(p, emb=rng.normal(size=(64, 16)).astype(np.float32))
    rep = visualize(p)
    assert rep["ok"]
    assert any(f["title"].startswith("Embedding") for f in rep["figures"])


def test_studio_signal_window(tmp_path):
    from obrian_desktop.core.studio_signal import is_signal_file, signal_window

    p = _signal_npy(tmp_path)
    assert is_signal_file(p)
    r = signal_window(p, start_s=1.0, stop_s=3.0, max_points=500)
    assert r["ok"] and r["rows"] == 2 and r["t0"] == 1.0 and r["t1"] == 3.0
    assert r["sfreq"] == 128.0 and len(r["data"]) == r["rows"] * r["cols"]
    assert any(e["label"] == "cue" for e in r["events"]) is False  # cue at 5 s, outside
    r2 = signal_window(p, start_s=0.0, stop_s=8.0)
    assert any(e["label"] == "cue" for e in r2["events"])
    # channel cap applies when names not passed explicitly
    assert len(r["names"]) <= 16
    bad = tmp_path / "x.txt"
    bad.write_text("hi")
    assert not is_signal_file(bad)
    r3 = signal_window(bad)
    assert not r3["ok"] and "error" in r3


def _studio_ctx(tmp_path, qapp):

    from obrian_desktop.core.context import DesktopContext
    from obrian_desktop.core.state import DesktopState
    from obrian_desktop.core.tasks import TaskManager

    state = DesktopState(path=tmp_path / "state.json")
    p = _signal_npy(tmp_path)
    state.add_recording(p)
    tasks = TaskManager()

    class _Sdk:
        runtime = type("R", (), {"config": type("C", (), {"results_dir": str(tmp_path)})()})()

    ctx = DesktopContext(sdk=_Sdk(), state=state, tasks=tasks, window=None)  # type: ignore[arg-type]
    return ctx


def _pump(qapp, ctl, timeout=10.0):
    import time

    deadline = time.time() + timeout
    while time.time() < deadline:
        qapp.processEvents()
        if not ctl.busy and ctl._view_task is None:
            return
        time.sleep(0.01)


def test_studio_interactive_viewer(tmp_path, qapp):
    from obrian_desktop.controllers.studio import StudioController

    ctx = _studio_ctx(tmp_path, qapp)
    ctl = StudioController(ctx)
    ctl.refresh()
    path = ctl.files[0]["path"]
    ctl.selectFile(path)
    _pump(qapp, ctl)
    assert ctl.viewerAvailable
    info = ctl.viewerInfo
    assert info["rows"] == 2 and info["sfreq"] == 128.0
    assert ctl.viewerData and len(ctl.viewerData) == info["rows"] * info["cols"]
    assert ctl.figures and any("Spectrum" in f["title"] for f in ctl.figures)
    # zoom + pan issue new windows
    ctl.viewerZoom(0.5)
    _pump(qapp, ctl)
    assert ctl.viewerInfo["t1"] - ctl.viewerInfo["t0"] < 35.0
    ctl.viewerPan(0.5)
    _pump(qapp, ctl)
    ctl.viewerPanTo(2.0, 5.0)
    _pump(qapp, ctl)
    assert abs(ctl.viewerInfo["t0"] - 2.0) < 0.5
    ctl.viewerReset()
    _pump(qapp, ctl)


def test_studio_channel_toggles(tmp_path, qapp):
    from obrian_desktop.controllers.studio import StudioController

    ctx = _studio_ctx(tmp_path, qapp)
    ctl = StudioController(ctx)
    ctl.refresh()
    ctl.selectFile(ctl.files[0]["path"])
    _pump(qapp, ctl)
    info = ctl.viewerInfo
    assert info["all_names"] == ["C1", "C2"]
    assert info["names"] == ["C1", "C2"]

    # hide C2 → single-channel window
    ctl.viewerToggleChannel("C2")
    _pump(qapp, ctl)
    assert ctl.viewerInfo["names"] == ["C1"]
    assert ctl.viewerInfo["rows"] == 1

    # the last visible channel cannot be removed
    ctl.viewerToggleChannel("C1")
    _pump(qapp, ctl)
    assert ctl.viewerInfo["names"] == ["C1"]

    # unknown names are ignored
    ctl.viewerToggleChannel("nope")
    _pump(qapp, ctl)
    assert ctl.viewerInfo["names"] == ["C1"]

    # show C2 again, then reset to defaults
    ctl.viewerToggleChannel("C2")
    _pump(qapp, ctl)
    assert ctl.viewerInfo["names"] == ["C1", "C2"]
    ctl.viewerResetChannels()
    _pump(qapp, ctl)
    assert ctl.viewerInfo["names"] == ["C1", "C2"]


def test_studio_compare_mode(tmp_path, qapp):
    from obrian_desktop.controllers.studio import StudioController

    ctx = _studio_ctx(tmp_path, qapp)
    other = tmp_path / "other.npy"
    np.save(other, np.arange(50.0))
    ctl = StudioController(ctx)
    ctl.refresh()
    path = ctl.files[0]["path"]
    base_titles = None
    ctl.selectFile(path)
    _pump(qapp, ctl)
    base_titles = [f["title"] for f in ctl.figures]
    assert base_titles and not any(t.startswith("B ·") for t in base_titles)

    # set a comparison file → figures render for both, B-prefixed
    ctl.setCompareFile(str(other))
    _pump(qapp, ctl)
    assert ctl.compareName == "other.npy"
    titles = [f["title"] for f in ctl.figures]
    assert ctl.info.get("compare") == "other.npy"
    assert any(t.startswith("B ·") for t in titles)
    assert len(titles) > len(base_titles)

    # missing compare file → error, state unchanged
    errors = []
    ctl.errorOccurred.connect(errors.append)
    ctl.setCompareFile(str(tmp_path / "nope.npy"))
    assert errors and ctl.compareName == "other.npy"

    # clear → back to single-file figures
    ctl.clearCompare()
    _pump(qapp, ctl)
    assert ctl.compareName == ""
    assert not any(t.startswith("B ·") for t in ctl.figures[0]["title"])


def test_studio_non_signal_has_no_viewer(tmp_path, qapp):
    from obrian_desktop.controllers.studio import StudioController

    ctx = _studio_ctx(tmp_path, qapp)
    arr = tmp_path / "arr.npy"
    np.save(arr, np.zeros(100))
    ctl = StudioController(ctx)
    ctl.refresh()
    ctl.selectFile(str(arr))
    _pump(qapp, ctl)
    assert not ctl.viewerAvailable
    assert ctl.figures  # array figure still rendered


# -- brain visualisations --------------------------------------------------------

_EEG_NAMES = ["Fp1", "Fp2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2", "Fz", "Cz", "Pz", "Oz"]


def _eeg_fif(tmp_path, montage=True):
    import mne

    sfreq, n = 100.0, 1000
    rng = np.random.default_rng(0)
    data = rng.standard_normal((len(_EEG_NAMES), n)).astype(np.float32)
    info = mne.create_info(_EEG_NAMES, sfreq, "eeg")
    if montage:
        info.set_montage(mne.channels.make_standard_montage("colin27_1020"))
    p = tmp_path / "eeg_raw.fif"
    mne.io.RawArray(data, info, verbose="ERROR").save(p, verbose="ERROR")
    return p


def test_visualize_fif_topomap(tmp_path):
    rep = visualize(_eeg_fif(tmp_path))
    assert rep["ok"] and rep["kind"] == "signal"
    titles = [f["title"] for f in rep["figures"]]
    assert "Topomap" in titles
    topo = rep["figures"][titles.index("Topomap")]
    assert _png_ok(topo["png_b64"])


def test_visualize_fif_no_positions_no_topomap(tmp_path):
    rep = visualize(_eeg_fif(tmp_path, montage=False))
    assert rep["ok"]
    assert "Topomap" not in [f["title"] for f in rep["figures"]]


def test_brain_figures_never_raise(tmp_path):
    from obrian_desktop.core.viz import brain

    assert brain.brain_figures(tmp_path / "nope.fif") == []
    arr = tmp_path / "a.npy"
    np.save(arr, np.zeros(10))
    assert brain.brain_figures(arr) == []


def test_cortical_skipped_without_template(tmp_path, monkeypatch):
    from obrian_desktop.core.viz import brain

    monkeypatch.setattr(brain, "fsaverage_dir", lambda: None)
    assert brain._cortical_fig(_eeg_fif(tmp_path)) is None
