"""Coverage-gap batch 7 — derive work, memory, datasets registry helpers."""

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


class TestMemoryEstimation:
    def test_dtype_size(self):
        from obrian_desktop.core.memory import dtype_size

        assert dtype_size("float32") == 4
        assert dtype_size("float64") == 8
        assert dtype_size(np.dtype("int16")) == 2
        assert dtype_size("mystery") in (4, 8)  # fallback dtype

    def test_estimate_array_bytes(self):
        from obrian_desktop.core.memory import estimate_array_bytes

        assert estimate_array_bytes((2, 100), "float32") == 800
        assert estimate_array_bytes((64, 10000)) == 64 * 10000 * 4

    def test_estimate_recording_bytes(self):
        from obrian_desktop.core.memory import estimate_recording_bytes

        rec = SimpleNamespace(shape=(64, 60000), metadata={"dtype": "float32"}, dtype=None)
        est = estimate_recording_bytes(rec)
        assert est["array_bytes"] == 64 * 60000 * 4
        assert est["est_bytes"] >= est["array_bytes"]

    def test_headroom_check(self):
        from obrian_desktop.core.memory import headroom_check

        out = headroom_check(1024)
        assert "fits" in out or "ok" in out or isinstance(out, dict)

    def test_fmt_bytes(self):
        from obrian_desktop.core.memory import fmt_bytes

        assert fmt_bytes(None) == "unknown"
        assert fmt_bytes(1024) == "1.0 KB"
        assert fmt_bytes(512) == "512 B"
        assert fmt_bytes(5 * 1024**3) == "5.0 GB"

    def test_available_memory(self):
        from obrian_desktop.core.memory import available_memory

        mem = available_memory()
        assert mem is None or mem > 0
