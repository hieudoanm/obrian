"""NWB ingestion — real round-trip files written with pynwb itself."""

from datetime import UTC

import numpy as np
import pytest

from obrian.core.exceptions import ValidationError
from obrian.data.formats import load_recording

pytest.importorskip("pynwb")


def _write_nwb(path, series_list, rate=1000.0, irregular=False):
    from datetime import datetime

    from pynwb import NWBHDF5IO, NWBFile
    from pynwb.ecephys import ElectricalSeries

    nwb = NWBFile(
        session_description="synthetic",
        identifier="test",
        session_start_time=datetime(2024, 1, 1, tzinfo=UTC),
    )
    device = nwb.create_device(name="probe")
    group = nwb.create_electrode_group(
        name="grid", description="d", location="cortex", device=device
    )
    n_ch = series_list[0][1].shape[1]
    for i in range(n_ch):
        nwb.add_electrode(
            id=i,
            x=0.0,
            y=0.0,
            z=0.0,
            imp=1.0,
            location="cortex",
            filtering="none",
            group=group,
        )
    table_region = nwb.create_electrode_table_region(region=list(range(n_ch)), description="all")
    for name, data in series_list:
        kwargs = dict(
            name=name,
            data=data,
            electrodes=table_region,
        )
        if irregular:
            n_t = data.shape[0]
            ts = np.arange(n_t) / rate
            ts[n_t // 2] += 0.002  # jitter
            kwargs["timestamps"] = ts
        else:
            kwargs["rate"] = rate
            kwargs["starting_time"] = 0.0
        es = ElectricalSeries(**kwargs)
        nwb.add_acquisition(es)
    with NWBHDF5IO(str(path), "w") as io:
        io.write(nwb)
    return path


class TestNwbIngestion:
    def test_roundtrip_transposed_with_rate(self, tmp_path):
        rng = np.random.default_rng(0)
        data = rng.standard_normal((500, 3)) * 1e-6  # volts, (time, ch)
        path = _write_nwb(tmp_path / "rec.nwb", [("ecephys", data)])
        rec = load_recording(path)
        arr = np.asarray(rec.data)
        assert arr.shape == (3, 500)
        assert np.allclose(arr, data.T, atol=1e-9)
        assert rec.modality == "ieeg"
        assert rec.source_format == "nwb"
        assert rec.sampling_rate == pytest.approx(1000.0)
        assert rec.metadata["nwb_series_name"] == "ecephys"

    def test_irregular_timestamps_reported_not_resampled(self, tmp_path):
        data = np.zeros((200, 2))
        path = _write_nwb(tmp_path / "rec.nwb", [("ecephys", data)], irregular=True)
        rec = load_recording(path)
        assert rec.metadata.get("nwb_max_jitter_s", 0) > 0.001
        assert rec.sampling_rate == pytest.approx(1000.0, rel=0.01)

    def test_multiple_series_refused_with_names(self, tmp_path):
        data = np.zeros((100, 2))
        path = _write_nwb(tmp_path / "rec.nwb", [("a", data), ("b", data)])
        with pytest.raises(ValidationError, match="multiple ElectricalSeries"):
            load_recording(path)

    def test_modality_override_accepted(self, tmp_path):
        data = np.zeros((100, 2))
        path = _write_nwb(tmp_path / "rec.nwb", [("ecephys", data)])
        rec = load_recording(path, modality="eeg")
        assert rec.modality == "eeg"

    def test_no_electrical_series_refused(self, tmp_path):
        from datetime import datetime

        from pynwb import NWBHDF5IO, NWBFile
        from pynwb.base import TimeSeries

        nwb = NWBFile(
            session_description="s",
            identifier="t",
            session_start_time=datetime(2024, 1, 1, tzinfo=UTC),
        )
        nwb.add_acquisition(TimeSeries(name="misc", data=[1.0, 2.0], unit="n/a", rate=1.0))
        path = tmp_path / "plain.nwb"
        with NWBHDF5IO(str(path), "w") as io:
            io.write(nwb)
        with pytest.raises(ValidationError, match="no ElectricalSeries"):
            load_recording(path)

    def test_conversion_factor_applied(self, tmp_path):
        from datetime import datetime

        from pynwb import NWBHDF5IO, NWBFile
        from pynwb.ecephys import ElectricalSeries

        nwb = NWBFile(
            session_description="s",
            identifier="t",
            session_start_time=datetime(2024, 1, 1, tzinfo=UTC),
        )
        device = nwb.create_device(name="probe")
        group = nwb.create_electrode_group(
            name="g", description="d", location="cortex", device=device
        )
        nwb.add_electrode(
            id=0,
            x=0.0,
            y=0.0,
            z=0.0,
            imp=1.0,
            location="cortex",
            filtering="none",
            group=group,
        )
        region = nwb.create_electrode_table_region(region=[0], description="one")
        data = np.ones((50, 1))
        es = ElectricalSeries(
            name="ecephys",
            data=data,
            electrodes=region,
            rate=500.0,
            starting_time=0.0,
            conversion=2.5,
        )
        nwb.add_acquisition(es)
        path = tmp_path / "conv.nwb"
        with NWBHDF5IO(str(path), "w") as io:
            io.write(nwb)
        rec = load_recording(path)
        assert np.allclose(np.asarray(rec.data), 2.5)

    def test_single_sample_rejected(self, tmp_path):
        data = np.zeros((1, 2))
        path = _write_nwb(tmp_path / "tiny.nwb", [("ecephys", data)])
        with pytest.raises(ValidationError, match="no samples"):
            load_recording(path)

    def test_one_dimensional_series_reshaped(self, tmp_path):
        data = np.zeros(100)  # single channel, 1-D
        path = _write_nwb(tmp_path / "mono.nwb", [("ecephys", data.reshape(-1, 1))])
        rec = load_recording(path)
        assert np.asarray(rec.data).shape == (1, 100)

    def test_missing_pynwb_hint(self, monkeypatch, tmp_path):
        import sys

        monkeypatch.setitem(sys.modules, "pynwb", None)
        path = tmp_path / "rec.nwb"
        path.write_bytes(b"fake")
        with pytest.raises(ValidationError, match="pynwb"):
            load_recording(path)

    def test_garbage_file_fails_loudly(self, tmp_path):
        path = tmp_path / "broken.nwb"
        path.write_bytes(b"not hdf5")
        with pytest.raises(ValidationError, match="Cannot read"):
            load_recording(path)


class TestNwbFileMetadata:
    def test_file_level_fields_ride_into_metadata(self, tmp_path):
        path = tmp_path / "rich.nwb"
        _write_nwb(path, [("es", np.zeros((100, 2), dtype=np.float32))])
        rec = load_recording(path)
        meta = rec.metadata
        assert meta["nwb_session_description"] == "synthetic"
        assert meta["nwb_session_start_time"]
        assert meta["nwb_n_electrodes"] == 2
        assert meta["nwb_series_name"] == "es"

    def test_absent_fields_stay_absent(self, tmp_path):
        path = tmp_path / "plain.nwb"
        _write_nwb(path, [("es", np.zeros((100, 2), dtype=np.float32))])
        rec = load_recording(path)
        # the synthetic writer sets no subject/institution — they must not
        # appear at all, never as empty strings or guesses
        assert "nwb_subject_id" not in rec.metadata
        assert "nwb_institution" not in rec.metadata

    def test_subject_fields_ride_into_metadata(self, tmp_path):
        from datetime import datetime

        from pynwb import NWBHDF5IO, NWBFile
        from pynwb.ecephys import ElectricalSeries
        from pynwb.file import Subject

        nwb = NWBFile(
            session_description="with subject",
            identifier="t",
            session_start_time=datetime(2024, 1, 1, tzinfo=UTC),
        )
        nwb.subject = Subject(subject_id="sub-01", species="Homo sapiens", sex="M")
        device = nwb.create_device(name="probe")
        group = nwb.create_electrode_group(
            name="grid", description="d", location="cortex", device=device
        )
        nwb.add_electrode(
            id=0,
            x=0.0,
            y=0.0,
            z=0.0,
            imp=1.0,
            location="cortex",
            filtering="none",
            group=group,
        )
        region = nwb.create_electrode_table_region(region=[0], description="one")
        series = ElectricalSeries(
            name="es", data=np.zeros((50, 1), dtype=np.float32), electrodes=region, rate=100.0
        )
        nwb.add_acquisition(series)
        path = tmp_path / "subj.nwb"
        with NWBHDF5IO(str(path), "w") as io:
            io.write(nwb)
        rec = load_recording(path)
        assert rec.metadata["nwb_subject_id"] == "sub-01"
        assert rec.metadata["nwb_species"] == "Homo sapiens"
        assert rec.metadata["nwb_sex"] == "M"
