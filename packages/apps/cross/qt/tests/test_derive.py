"""Derived-recording extraction — window clip written as npy + sidecar."""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest

pytestmark = pytest.mark.usefixtures("obrian_home")


class TestDeriveWork:
    def test_derive_writes_npy_and_sidecar(self, tmp_path):
        from obrian_desktop.controllers.recordings.derive import DeriveController

        # source recording with a proper sidecar so extract_window works
        src = tmp_path / "src.npy"
        np.save(src, np.random.default_rng(0).standard_normal((2, 1000)).astype(np.float32))
        src.with_suffix(".npy.json").write_text(
            json.dumps({"sampling_rate": 250.0, "modality": "eeg", "channel_names": ["a", "b"]})
        )
        entry = SimpleNamespace(
            path=str(src),
            modality="eeg",
            name="src.npy",
            subject=None,
            session=None,
            task=None,
        )
        dest = tmp_path / "clip.npy"
        out = DeriveController._derive_work(object(), entry, dest, 1.0, 2.0)
        assert out == str(dest)
        data = np.load(dest)
        assert data.shape[0] == 2
        assert data.shape[1] == 250  # exactly 1s at 250Hz
        sidecar = json.loads(dest.with_suffix(".npy.json").read_text())
        assert sidecar["sampling_rate"] == 250.0
        assert sidecar["modality"] == "eeg"
        assert sidecar["channel_names"] == ["a", "b"]
        assert sidecar["derived_from"]["start_s"] == 1.0
        assert sidecar["derived_from"]["stop_s"] == 2.0
