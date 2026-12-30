"""SDK-backed windowed reads for in-memory formats (xdf/neo/nwb)."""

from __future__ import annotations

import numpy as np
import pytest

pytestmark = pytest.mark.usefixtures("obrian_home")


class TestWindowSdkGaps:
    def test_extract_sdk_full_fidelity(self, monkeypatch, tmp_path):
        import obrian.data.formats as fmt

        arr = np.random.default_rng(0).standard_normal((3, 500)).astype(np.float32)

        class FakeRec:
            data = arr
            sampling_rate = 100.0
            channel_names = ["a", "b", "c"]
            units = "V"

        monkeypatch.setattr(fmt, "load_recording", lambda p, modality=None: FakeRec())
        from obrian_desktop.core.inspect.window_sdk import extract_sdk

        path = tmp_path / "rec.xdf"
        path.write_bytes(b"fake")
        out = extract_sdk(path, 0.0, 2.0, ["a", "c"])
        assert out["data"].shape[0] == 2  # channel subset
        assert out["names"] == ["a", "c"]
        assert out["sfreq"] == 100.0
        assert out["units"] == "V"
        # 2s at 100Hz = 200 samples, full fidelity (no decimation)
        assert out["data"].shape[1] == 200

    def test_sdk_window_non_2d_rejected(self, monkeypatch, tmp_path):
        import obrian.data.formats as fmt

        class FakeRec:
            data = np.zeros((2, 2, 2))
            sampling_rate = 100.0
            channel_names = []
            units = None

        monkeypatch.setattr(fmt, "load_recording", lambda p, modality=None: FakeRec())
        from obrian_desktop.core.inspect.window_sdk import sdk_window

        path = tmp_path / "rec.xdf"
        path.write_bytes(b"fake")
        with pytest.raises(ValueError, match="no channel×time"):
            sdk_window(path, 0.0, 1.0, None, 1000)

    def test_loader_error_wrapped(self, monkeypatch, tmp_path):
        import obrian.data.formats as fmt

        def boom(p, modality=None):
            raise RuntimeError("corrupt stream")

        monkeypatch.setattr(fmt, "load_recording", boom)
        from obrian_desktop.core.inspect.window_sdk import sdk_window

        path = tmp_path / "rec.xdf"
        path.write_bytes(b"fake")
        with pytest.raises(ValueError, match="corrupt stream"):
            sdk_window(path, 0.0, 1.0, None, 1000)
