"""XDF/LSL ingestion — pyxdf is read-only and cannot write fixture files,
so load_xdf is monkeypatched with the exact structure pyxdf produces:
numpy time_series/time_stamps plus nested-list info dicts."""

import numpy as np
import pytest

from obrian.core.exceptions import ValidationError
from obrian.data.formats import load_recording

pytest.importorskip("pyxdf")


def _info(stype: str, name: str, srate: float, labels: list[str] | None = None):
    info = {
        "type": [stype],
        "name": [name],
        "nominal_srate": [str(srate)],
        "channel_count": [str(len(labels or ["ch0"]))],
        "desc": [{}],
    }
    if labels:
        info["desc"] = [
            {
                "channels": [
                    {
                        "channel": [
                            {"label": [lab], "unit": ["microvolts"], "type": [stype]}
                            for lab in labels
                        ]
                    }
                ]
            }
        ]
    return info


def _stream(stype, name, srate, data, stamps, labels=None):
    try:
        series = np.asarray(data, dtype=float)
    except (ValueError, TypeError):
        series = data  # marker streams carry strings
    return {
        "info": _info(stype, name, srate, labels),
        "time_series": series,
        "time_stamps": np.asarray(stamps, dtype=float),
        "footer": {"info": [{}]},
    }


@pytest.fixture
def fake_xdf(monkeypatch, tmp_path):
    """Install a pyxdf.load_xdf stub returning the queued stream list."""
    import pyxdf

    def install(streams):
        monkeypatch.setattr(pyxdf, "load_xdf", lambda *a, **k: (streams, {}))

    path = tmp_path / "rec.xdf"
    path.write_bytes(b"XDF:fake")
    return install, path


class TestXdfIngestion:
    def test_eeg_stream_loads_transposed_with_labels(self, fake_xdf):
        install, path = fake_xdf
        rng = np.random.default_rng(0)
        data = rng.standard_normal((500, 4))  # (samples, channels) as pyxdf gives
        stamps = np.arange(500) / 250.0
        install([_stream("EEG", "headset", 250.0, data, stamps, ["Fp1", "Fp2", "F3", "F4"])])
        rec = load_recording(path)
        arr = np.asarray(rec.data)
        assert arr.shape == (4, 500)  # transposed to (channels, samples)
        assert np.allclose(arr, data.T)
        assert rec.modality == "eeg"
        assert rec.source_format == "xdf"
        assert rec.channel_names == ["Fp1", "Fp2", "F3", "F4"]
        assert rec.sampling_rate == pytest.approx(250.0)

    def test_jittered_timestamps_reported_not_resampled(self, fake_xdf):
        install, path = fake_xdf
        data = np.zeros((100, 2))
        stamps = np.arange(100) / 100.0
        stamps[50] += 0.003  # one jittered sample
        install([_stream("EEG", "jittery", 100.0, data, stamps)])
        rec = load_recording(path)
        assert rec.metadata["xdf_max_jitter_s"] > 0.001
        # the data itself must be untouched — no interpolation
        assert np.asarray(rec.data).shape == (2, 100)
        assert "xdf_effective_srate" in rec.metadata

    def test_marker_stream_becomes_annotations(self, fake_xdf):
        install, path = fake_xdf
        eeg = _stream("EEG", "amp", 250.0, np.zeros((250, 2)), np.arange(250) / 250.0)
        markers = _stream("Markers", "stim", 0.0, [["start"], ["end"]], [1.0, 2.0])
        install([eeg, markers])
        rec = load_recording(path)
        ann = rec.metadata["annotations"]
        assert [a["description"] for a in ann] == ["start", "end"]
        assert ann[0]["onset_s"] == pytest.approx(0.0)
        assert ann[1]["onset_s"] == pytest.approx(1.0)

    def test_ieeg_stream_type_maps_to_ieeg(self, fake_xdf):
        install, path = fake_xdf
        install([_stream("sEEG", "depth", 1000.0, np.zeros((100, 2)), np.arange(100) / 1000.0)])
        rec = load_recording(path)
        assert rec.modality == "ieeg"

    def test_multiple_physio_streams_refused_with_listing(self, fake_xdf):
        install, path = fake_xdf
        eeg = _stream("EEG", "scalp", 250.0, np.zeros((10, 2)), np.arange(10) / 250.0)
        meg = _stream("MEG", "helmet", 1000.0, np.zeros((10, 2)), np.arange(10) / 1000.0)
        install([eeg, meg])
        with pytest.raises(ValidationError, match="multiple physiological streams"):
            load_recording(path)

    def test_no_physio_stream_refused_with_types(self, fake_xdf):
        install, path = fake_xdf
        install([_stream("Markers", "stim", 0.0, [["x"]], [0.0])])
        with pytest.raises(ValidationError, match="no physiological stream"):
            load_recording(path)

    def test_modality_override_conflict_rejected(self, fake_xdf):
        install, path = fake_xdf
        install([_stream("EEG", "amp", 250.0, np.zeros((10, 2)), np.arange(10) / 250.0)])
        with pytest.raises(ValidationError, match="conflicts"):
            load_recording(path, modality="meg")

    def test_empty_stream_refused(self, fake_xdf):
        install, path = fake_xdf
        install([_stream("EEG", "amp", 250.0, np.zeros((0, 2)), np.array([]))])
        with pytest.raises(ValidationError, match="no samples"):
            load_recording(path)

    def test_fallback_channel_names_without_desc(self, fake_xdf):
        install, path = fake_xdf
        install([_stream("EEG", "amp", 250.0, np.zeros((10, 3)), np.arange(10) / 250.0)])
        rec = load_recording(path)
        assert rec.channel_names == ["ch0", "ch1", "ch2"]

    def test_no_timestamps_falls_back_to_nominal_rate(self, fake_xdf):
        install, path = fake_xdf
        install([_stream("EEG", "amp", 128.0, np.zeros((10, 2)), np.array([]))])
        rec = load_recording(path)
        assert rec.sampling_rate == pytest.approx(128.0)

    def test_unreadable_file_fails_loudly(self, monkeypatch, tmp_path):
        import pyxdf

        def boom(*a, **k):
            raise ValueError("corrupt chunk")

        monkeypatch.setattr(pyxdf, "load_xdf", boom)
        path = tmp_path / "rec.xdf"
        path.write_bytes(b"XDF:fake")
        with pytest.raises(ValidationError, match="Cannot read"):
            load_recording(path)

    def test_rate_drift_reported(self, fake_xdf):
        install, path = fake_xdf
        # nominal 250 Hz but actual timestamps at 100 Hz — 60% drift
        install([_stream("EEG", "amp", 250.0, np.zeros((100, 2)), np.arange(100) / 100.0)])
        rec = load_recording(path)
        assert rec.metadata.get("xdf_rate_drift_pct", 0) > 1.0

    def test_degenerate_timestamps_fall_back_to_nominal(self, fake_xdf):
        install, path = fake_xdf
        stamps = np.zeros(50)  # all equal — no positive diffs
        install([_stream("EEG", "amp", 128.0, np.zeros((50, 2)), stamps)])
        rec = load_recording(path)
        assert rec.sampling_rate == pytest.approx(128.0)

    def test_no_streams_refused(self, fake_xdf):
        install, path = fake_xdf
        install([])
        with pytest.raises(ValidationError, match="no streams"):
            load_recording(path)

    def test_one_dimensional_series_reshaped(self, fake_xdf):
        install, path = fake_xdf
        install([_stream("EEG", "mono", 250.0, np.zeros(100), np.arange(100) / 250.0)])
        rec = load_recording(path)
        assert np.asarray(rec.data).shape == (1, 100)

    def test_marker_without_timestamps_skipped(self, fake_xdf):
        install, path = fake_xdf
        eeg = _stream("EEG", "amp", 250.0, np.zeros((10, 2)), np.arange(10) / 250.0)
        markers = _stream("Markers", "stim", 0.0, [["x"]], [0.0])
        markers["time_stamps"] = None
        install([eeg, markers])
        rec = load_recording(path)
        assert "annotations" not in rec.metadata

    def test_malformed_channel_desc_falls_back(self, fake_xdf):
        install, path = fake_xdf
        stream = _stream("EEG", "amp", 250.0, np.zeros((10, 2)), np.arange(10) / 250.0)
        stream["info"]["desc"] = [{"channels": [{"channel": ["not-a-dict", 42]}]}]
        install([stream])
        rec = load_recording(path)
        assert rec.channel_names == ["ch0", "ch1"]

    def test_malformed_marker_stamps_swallowed(self, fake_xdf):
        install, path = fake_xdf
        eeg = _stream("EEG", "amp", 250.0, np.zeros((10, 2)), np.arange(10) / 250.0)
        markers = _stream("Markers", "stim", 0.0, [["x"]], [0.0])
        markers["time_stamps"] = "garbage-not-an-array"
        install([eeg, markers])
        rec = load_recording(path)
        assert rec.modality == "eeg"  # load survives malformed markers

    def test_missing_pyxdf_hint(self, monkeypatch, tmp_path):
        import sys

        monkeypatch.setitem(sys.modules, "pyxdf", None)
        path = tmp_path / "rec.xdf"
        path.write_bytes(b"XDF:fake")
        with pytest.raises(ValidationError, match="pyxdf"):
            load_recording(path)
