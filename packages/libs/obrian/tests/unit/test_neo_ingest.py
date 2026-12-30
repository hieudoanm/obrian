"""Neo-backed ingestion (Blackrock/Neuralynx/Plexon) — proprietary binary
formats with no writers, so neo IO classes are monkeypatched with realistic
quantity-carrying analog-signal structures."""

import sys
from types import SimpleNamespace

import numpy as np
import pytest

from obrian.core.exceptions import ValidationError
from obrian.data.formats import load_recording

pq = pytest.importorskip("quantities")
pytest.importorskip("neo.io")


def _signal(data_uv: np.ndarray, rate_hz: float, unit="uV", names=None):
    """A realistic neo AnalogSignal stand-in built on true quantities."""
    arr = np.asarray(data_uv, dtype=float) * pq.UnitQuantity("microvolt", 1e-6 * pq.V, "uV")
    arr.sampling_rate = rate_hz * pq.Hz
    arr.name = "continuous"
    if names is not None:
        arr.array_annotations = {"channel_names": np.asarray(names)}
    return arr


def _block(signals_per_segment: list[list]):
    segments = [SimpleNamespace(analogsignals=sigs) for sigs in signals_per_segment]
    return SimpleNamespace(segments=segments)


@pytest.fixture
def fake_neo(monkeypatch, tmp_path):
    import neo.io

    def install(block, ext: str = ".ns6"):
        cls_name = {
            "nev": "BlackrockIO",
            "ns6": "BlackrockIO",
            "plx": "PlexonIO",
            "ncs": "NeuralynxIO",
        }[ext.lstrip(".")]

        class FakeIO:
            def __init__(self, filename=None):
                self.filename = filename

            def read_block(self, lazy=False):
                return block

        monkeypatch.setattr(neo.io, cls_name, FakeIO)
        path = tmp_path / f"rec{ext}"
        path.write_bytes(b"fake")
        return path

    return install


class TestNeoIngestion:
    def test_blackrock_loads_transposed_in_volts(self, fake_neo):
        data = np.random.default_rng(0).standard_normal((1000, 4))  # (samples, ch)
        sig = _signal(data, 2000.0, names=["elec1", "elec2", "elec3", "elec4"])
        path = fake_neo(_block([[sig]]), ".ns6")
        rec = load_recording(path)
        arr = np.asarray(rec.data)
        assert arr.shape == (4, 1000)
        # uV -> V rescale is a factor of 1e-6
        assert np.allclose(arr, data.T * 1e-6)
        assert rec.modality == "ieeg"
        assert rec.units == "V"
        assert rec.sampling_rate == pytest.approx(2000.0)
        assert rec.channel_names == ["elec1", "elec2", "elec3", "elec4"]
        assert rec.metadata["acquisition_system"] == "Blackrock"

    def test_multiple_segments_refused(self, fake_neo):
        sig = _signal(np.zeros((10, 2)), 1000.0)
        path = fake_neo(_block([[sig], [sig]]))
        with pytest.raises(ValidationError, match="segments"):
            load_recording(path)

    def test_multiple_signals_refused(self, fake_neo):
        sigs = [_signal(np.zeros((10, 2)), 1000.0), _signal(np.zeros((10, 2)), 1000.0)]
        path = fake_neo(_block([sigs]))
        with pytest.raises(ValidationError, match="never merges"):
            load_recording(path)

    def test_modality_override_accepted(self, fake_neo):
        sig = _signal(np.zeros((10, 2)), 1000.0)
        path = fake_neo(_block([[sig]]), ".plx")
        rec = load_recording(path, modality="eeg")
        assert rec.modality == "eeg"

    def test_neuralynx_reads_parent_directory(self, fake_neo):
        import neo.io

        captured = {}

        class CaptureIO:
            def __init__(self, filename=None):
                captured["filename"] = filename

            def read_block(self, lazy=False):
                return _block([[_signal(np.zeros((10, 2)), 1000.0)]])

        monkeypatch_target = neo.io.NeuralynxIO
        import neo.io as nio

        nio.NeuralynxIO = CaptureIO
        try:
            # build a path inside a dataset directory
            import pathlib
            import tempfile

            ds = pathlib.Path(tempfile.mkdtemp())
            ncs = ds / "CSC1.ncs"
            ncs.write_bytes(b"fake")
            rec = load_recording(ncs)
            assert captured["filename"] == str(ds)
            assert rec.metadata["acquisition_system"] == "Neuralynx"
        finally:
            nio.NeuralynxIO = monkeypatch_target

    def test_no_segments_refused(self, fake_neo):
        path = fake_neo(_block([]))
        with pytest.raises(ValidationError, match="no data segments"):
            load_recording(path)

    def test_no_signals_refused(self, fake_neo):
        path = fake_neo(_block([[]]))
        with pytest.raises(ValidationError, match="no continuous signals"):
            load_recording(path)

    def test_fallback_channel_names(self, fake_neo):
        sig = _signal(np.zeros((10, 3)), 1000.0)  # no array_annotations
        path = fake_neo(_block([[sig]]))
        rec = load_recording(path)
        assert rec.channel_names == ["ch0", "ch1", "ch2"]

    def test_non_electrical_units_kept_honestly(self, fake_neo):
        # amperes cannot rescale to volts — the loader must keep native units
        arr = np.zeros((10, 2)) * pq.A
        arr.sampling_rate = 1000.0 * pq.Hz
        arr.name = "current"
        path = fake_neo(_block([[arr]]))
        rec = load_recording(path)
        assert rec.units != "V"
        assert "neo_units_unconverted" in rec.metadata

    def test_missing_sampling_rate_passes_through_none(self, fake_neo):
        arr = np.zeros((10, 2)) * pq.UnitQuantity("microvolt", 1e-6 * pq.V, "uV")
        arr.name = "no-rate"
        # no sampling_rate attribute at all
        path = fake_neo(_block([[arr]]))
        rec = load_recording(path)
        assert rec.sampling_rate is None

    def test_read_failure_wrapped(self, monkeypatch, tmp_path):
        import neo.io

        class BrokenIO:
            def __init__(self, filename=None):
                pass

            def read_block(self, lazy=False):
                raise OSError("bad header")

        monkeypatch.setattr(neo.io, "BlackrockIO", BrokenIO)
        path = tmp_path / "rec.ns6"
        path.write_bytes(b"fake")
        with pytest.raises(ValidationError, match="Cannot read"):
            load_recording(path)

    def test_single_channel_1d_signal(self, fake_neo):
        arr = np.zeros(50) * pq.UnitQuantity("microvolt", 1e-6 * pq.V, "uV")
        arr.sampling_rate = 1000.0 * pq.Hz
        arr.name = "mono"
        path = fake_neo(_block([[arr]]))
        rec = load_recording(path)
        assert np.asarray(rec.data).shape == (1, 50)

    def test_missing_neo_hint(self, monkeypatch, tmp_path):
        monkeypatch.setitem(sys.modules, "neo.io", None)
        monkeypatch.setitem(sys.modules, "neo", None)
        path = tmp_path / "rec.ns6"
        path.write_bytes(b"fake")
        with pytest.raises(ValidationError, match="python-neo"):
            load_recording(path)
