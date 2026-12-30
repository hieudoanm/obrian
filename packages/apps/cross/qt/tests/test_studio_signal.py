"""Studio interactive signal viewer — bounded windowed reads over real files."""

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
