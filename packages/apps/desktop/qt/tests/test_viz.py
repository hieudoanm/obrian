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
    assert rep["ok"] and rep["count"] == 2 and len(rep["figures"]) == 2
    titles = {f["title"] for f in rep["figures"]}
    assert titles == {"a", "b"}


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
