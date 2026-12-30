"""Coverage-gap batch 5 — studio signal viewer + session slots."""

from __future__ import annotations

import numpy as np
import pytest

pytestmark = pytest.mark.usefixtures("obrian_home")


def _signal_npy(path, n_ch=3, n_samples=2000):
    rng = np.random.default_rng(0)
    np.save(path, rng.standard_normal((n_ch, n_samples)).astype(np.float32))
    import json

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


class TestStudioSignal:
    def test_is_signal_file_suffix(self, tmp_path):
        from obrian_desktop.core.studio_signal import is_signal_file

        assert is_signal_file(tmp_path / "x.edf")
        assert is_signal_file(tmp_path / "x.npy")
        assert not is_signal_file(tmp_path / "x.obrian")

    def test_signal_window_real_npy(self, tmp_path):
        from obrian_desktop.core.studio_signal import signal_window

        path = _signal_npy(tmp_path / "sig.npy")
        out = signal_window(path, start_s=0.0, stop_s=5.0)
        assert out["ok"] is True
        assert out["rows"] > 0
        assert out["cols"] > 0
        assert len(out["data"]) == out["rows"] * out["cols"]
        assert isinstance(out["events"], list)

    def test_signal_window_never_raises_on_garbage(self, tmp_path):
        from obrian_desktop.core.studio_signal import signal_window

        bad = tmp_path / "broken.npy"
        bad.write_bytes(b"junk")
        out = signal_window(bad, start_s=0.0, stop_s=1.0)
        assert out["ok"] is False
        assert out["error"]

    def test_signal_window_duration_fallback(self, tmp_path):
        from obrian_desktop.core.studio_signal import signal_window

        path = _signal_npy(tmp_path / "sig.npy")
        out = signal_window(path, start_s=0.0)
        assert out["ok"] is True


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
        import zipfile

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
