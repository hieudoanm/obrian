"""Inspection coverage for the tier-1/2 ingestion formats."""

import numpy as np
import pytest

from obrian_desktop.core.bids.entities import SUFFIXES, file_suffix
from obrian_desktop.core.inspect import inspect_file, read_window


class TestScannerRecognition:
    @pytest.mark.parametrize(
        "suffix",
        [".xdf", ".nwb", ".ns6", ".nev", ".plx", ".ncs", ".dtseries.nii", ".ptseries.nii"],
    )
    def test_new_formats_are_inspectable_in_scanner(self, suffix):
        assert SUFFIXES[suffix]["inspectable"] is True

    @pytest.mark.parametrize("suffix", [".ds", ".sqd", ".con"])
    def test_meg_formats_now_inspectable(self, suffix):
        assert SUFFIXES[suffix]["inspectable"] is True

    def test_compound_cifti_suffixes_resolve(self):
        assert file_suffix("sub-01_bold.dtseries.nii") == ".dtseries.nii"
        assert file_suffix("sub-01_bold.ptseries.nii") == ".ptseries.nii"
        assert file_suffix("bold.nii.gz") == ".nii.gz"


def _sdk_recording(arr, rate=250.0, names=None):
    """A minimal BrainRecording-shaped stand-in for the SDK loader."""
    from types import SimpleNamespace

    return SimpleNamespace(
        data=arr,
        modality="eeg",
        sampling_rate=rate,
        channel_names=names or [f"ch{i}" for i in range(arr.shape[0])],
        channel_units=["V"] * arr.shape[0],
        units="V",
        metadata={"annotations": []},
    )


@pytest.fixture
def fake_loader(monkeypatch):
    def install(arr, rate=250.0, names=None):
        import obrian.data.formats as fmt

        def fake(path, modality=None):
            return _sdk_recording(arr, rate, names)

        monkeypatch.setattr(fmt, "load_recording", fake)

    return install


class TestSdkMemoryInspection:
    def test_inspect_reports_metadata(self, fake_loader, tmp_path):
        arr = np.zeros((4, 1000))
        fake_loader(arr)
        path = tmp_path / "rec.xdf"
        path.write_bytes(b"XDF:fake")
        rep = inspect_file(path)
        assert rep["ok"] is True
        assert rep["n_channels"] == 4
        assert rep["n_samples"] == 1000
        assert rep["sfreq"] == 250.0
        assert rep["modality"] == "eeg"

    def test_loader_error_surfaces(self, monkeypatch, tmp_path):
        import obrian.data.formats as fmt

        def boom(path, modality=None):
            raise ValueError("no physiological stream")

        monkeypatch.setattr(fmt, "load_recording", boom)
        path = tmp_path / "rec.nwb"
        path.write_bytes(b"fake")
        rep = inspect_file(path)
        assert rep["ok"] is False
        assert "no physiological stream" in rep["error"]

    def test_window_slices_loaded_array(self, fake_loader, tmp_path):
        rng = np.random.default_rng(0)
        arr = rng.standard_normal((2, 1000))
        fake_loader(arr, rate=100.0, names=["a", "b"])
        path = tmp_path / "rec.ns6"
        path.write_bytes(b"fake")
        win = read_window(path, start_s=0.0, stop_s=1.0)
        assert win["rows"] == 2
        assert win["cols"] > 0
        assert win["names"] == ["a", "b"]

    def test_window_requires_rate(self, fake_loader, tmp_path):
        fake_loader(np.zeros((2, 100)), rate=None)
        path = tmp_path / "rec.plx"
        path.write_bytes(b"fake")
        with pytest.raises(ValueError, match="Sampling rate"):
            read_window(path, start_s=0.0, stop_s=1.0)
