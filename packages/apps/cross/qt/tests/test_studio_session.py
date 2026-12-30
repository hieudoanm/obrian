"""Studio session — file list, selection, compare and render paths."""

from __future__ import annotations

import json
import zipfile

import numpy as np
import pytest

pytestmark = pytest.mark.usefixtures("obrian_home")


def _signal_npy(path, n_ch=3, n_samples=2000):
    rng = np.random.default_rng(0)
    np.save(path, rng.standard_normal((n_ch, n_samples)).astype(np.float32))

    path.with_suffix(".npy.json").write_text(
        json.dumps(
            {
                "sampling_rate": 200.0,
                "modality": "eeg",
                "channel_names": ["c0", "c1", "c2"][:n_ch],
            }
        )
    )
    return path


def _fake_visualize(ok=True, figures=None, error=None):
    def visualize(path, sdk):
        if not ok:
            return {"ok": False, "error": error or "nope"}
        return {"ok": True, "figures": list(figures or [])}

    return visualize


class TestStudioSession:
    def _ctrl(self, ctx):
        from obrian_desktop.controllers.studio.session import SessionMixin

        emitted = []

        class Sig:
            def emit(self, *a):
                emitted.append(a)

        class Ctrl(SessionMixin):
            def __init__(self):
                self.ctx = ctx
                self._files = []
                self._selected = ""
                self._compare = None
                self._busy = False
                self._task = None
                self.filesChanged = Sig()
                self.errorOccurred = Sig()
                self.figuresChanged = Sig()
                self.viewerChanged = Sig()
                self._v_available = False

            def _wire(self):
                pass

            def _submit_view(self, path):
                pass

        return Ctrl(), emitted

    def test_refresh_lists_recordings_and_results(self, ctx, state, tmp_path):
        f = _signal_npy(tmp_path / "rec.npy")
        state.add_recording(f, modality="eeg")
        ctrl, emitted = self._ctrl(ctx)
        ctrl.refresh()
        kinds = {x["kind"] for x in ctrl._files}
        assert "recording" in kinds

    def test_select_file_renders(self, ctx, tmp_path, qapp):
        f = _signal_npy(tmp_path / "rec.npy")
        ctrl, _ = self._ctrl(ctx)
        ctrl.render(str(f))
        assert ctrl._selected == str(f)
        assert ctrl._busy is True
        ctrl._task = None
        ctrl._busy = False

    def test_render_noop_when_busy(self, ctx, tmp_path):
        f = _signal_npy(tmp_path / "rec.npy")
        ctrl, _ = self._ctrl(ctx)
        ctrl._busy = True
        ctrl.render(str(f))
        assert ctrl._selected == ""  # unchanged

    def test_compare_missing_file_errors(self, ctx, tmp_path):
        ctrl, emitted = self._ctrl(ctx)
        ctrl.setCompareFile(str(tmp_path / "nowhere.npy"))
        assert any("not found" in str(e[0]) for e in emitted)

    def test_clear_compare(self, ctx, tmp_path):
        ctrl, _ = self._ctrl(ctx)
        ctrl.clearCompare()  # noop when none set
        f = _signal_npy(tmp_path / "rec.npy")
        ctrl._compare = str(f)
        ctrl.clearCompare()
        assert ctrl._compare is None

    def test_result_files_globs_output_dir(self, ctx, state, tmp_path):

        outdir = tmp_path / "results"
        outdir.mkdir()
        z = outdir / "x.obrian"
        with zipfile.ZipFile(z, "w") as zf:
            zf.writestr("a", "b")
        state.settings.output_dir = str(outdir)
        ctrl, _ = self._ctrl(ctx)
        ctrl.refresh()
        results = [x for x in ctrl._files if x["kind"] == "result"]
        assert any("x.obrian" in r["path"] for r in results)


class TestStudioRender:
    def test_render_without_compare(self, monkeypatch):
        import obrian_desktop.core.viz as viz

        monkeypatch.setattr(viz, "visualize", _fake_visualize(figures=[{"title": "raw"}]))
        from obrian_desktop.controllers.studio.session import _render

        rep = _render("/x/sig.npy", sdk=None)
        assert rep["ok"] is True
        assert len(rep["figures"]) == 1
        assert "compare" not in rep

    def test_render_with_compare_merges_figures(self, monkeypatch, tmp_path):
        import obrian_desktop.core.viz as viz

        monkeypatch.setattr(viz, "visualize", _fake_visualize(figures=[{"title": "fig"}]))
        other = tmp_path / "other.npy"
        other.write_bytes(b"x")
        from obrian_desktop.controllers.studio.session import _render

        rep = _render("/x/sig.npy", sdk=None, compare=str(other))
        assert rep["compare"] == "other.npy"
        assert len(rep["figures"]) == 2
        assert rep["figures"][1]["title"].startswith("B · ")

    def test_render_compare_failure_reported(self, monkeypatch, tmp_path):
        import obrian_desktop.core.viz as viz

        calls = []

        def visualize(path, sdk):
            calls.append(path)
            if len(calls) == 1:
                return {"ok": True, "figures": [{"title": "main"}]}
            return {"ok": False, "error": "cannot render"}

        monkeypatch.setattr(viz, "visualize", visualize)
        other = tmp_path / "other.npy"
        other.write_bytes(b"x")
        from obrian_desktop.controllers.studio.session import _render

        rep = _render("/x/sig.npy", sdk=None, compare=str(other))
        assert rep["compare_error"] == "cannot render"

    def test_render_compare_exception_captured(self, monkeypatch, tmp_path):
        import obrian_desktop.core.viz as viz

        calls = []

        def visualize(path, sdk):
            calls.append(path)
            if len(calls) == 1:
                return {"ok": True, "figures": []}
            raise RuntimeError("boom")

        monkeypatch.setattr(viz, "visualize", visualize)
        other = tmp_path / "other.npy"
        other.write_bytes(b"x")
        from obrian_desktop.controllers.studio.session import _render

        rep = _render("/x/sig.npy", sdk=None, compare=str(other))
        assert "RuntimeError" in rep["compare_error"]
