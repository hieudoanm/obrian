"""NWB/GIFTI detail rendering — inspect enrichment + surface heatmap."""

from __future__ import annotations

import numpy as np
import pytest

from obrian_desktop.core.inspect import inspect_file

nib = pytest.importorskip("nibabel")


def _write_func_gii(path, matrix):
    from nibabel.gifti import GiftiDataArray, GiftiImage

    arrays = [
        GiftiDataArray(data=matrix[:, t].astype(np.float32).copy(), intent="NIFTI_INTENT_NONE")
        for t in range(matrix.shape[1])
    ]
    nib.save(GiftiImage(darrays=arrays), str(path))


class TestGiftiInspectDetail:
    def test_func_gii_has_shape_dtype_intents(self, tmp_path):
        rng = np.random.default_rng(0)
        _write_func_gii(tmp_path / "bold.func.gii", rng.standard_normal((50, 6)))
        out = inspect_file(tmp_path / "bold.func.gii")
        assert out["ok"] is True
        assert out["shape"] == [50, 6]  # vertices × frames
        assert out["dtype"] is not None
        assert out["gifti_frames"] == 6
        assert out["gifti_vertices"] == 50
        assert isinstance(out["gifti_intents"], list)


class TestNwbInspectDetail:
    def test_nwb_metadata_surfaces(self, tmp_path):
        pytest.importorskip("pynwb")
        from datetime import UTC, datetime

        from pynwb import NWBHDF5IO, NWBFile
        from pynwb.ecephys import ElectricalSeries

        nwb = NWBFile("test session", "sess-1", datetime.now(UTC))
        nwb.institution = "Test Institute"
        dev = nwb.create_device("dev")
        grp = nwb.create_electrode_group("grp", "desc", "loc", dev)
        for _i in range(4):
            nwb.add_electrode(
                x=0.0, y=0.0, z=0.0, imp=0.0, location="loc", filtering="none", group=grp
            )
        region = nwb.electrodes.create_region(
            name="electrodes", region=[0, 1, 2, 3], description="all"
        )
        data = np.random.default_rng(0).standard_normal((500, 4))
        es = ElectricalSeries(name="es", data=data, electrodes=region, rate=500.0)
        nwb.add_acquisition(es)
        path = tmp_path / "sess.nwb"
        with NWBHDF5IO(str(path), "w") as io:
            io.write(nwb)

        out = inspect_file(path)
        assert out["ok"] is True
        assert out["nwb_institution"] == "Test Institute"
        assert out["nwb_series_name"] == "es"
        assert out["nwb_n_electrodes"] == 4
        assert out["nwb_session_description"] == "test session"
        # session id flows into the standard slot for the Acquisition section
        assert out["nwb_native_unit"] is not None

    def test_nwb_absent_fields_stay_absent(self, tmp_path):
        pytest.importorskip("pynwb")
        from datetime import UTC, datetime

        from pynwb import NWBHDF5IO, NWBFile
        from pynwb.ecephys import ElectricalSeries

        nwb = NWBFile("d", "s", datetime.now(UTC))  # no institution, no subject
        dev = nwb.create_device("dev")
        grp = nwb.create_electrode_group("grp", "desc", "loc", dev)
        nwb.add_electrode(x=0.0, y=0.0, z=0.0, imp=0.0, location="loc", filtering="none", group=grp)
        region = nwb.electrodes.create_region(name="electrodes", region=[0], description="one")
        es = ElectricalSeries(name="es", data=np.zeros((100, 1)), electrodes=region, rate=100.0)
        nwb.add_acquisition(es)
        path = tmp_path / "bare.nwb"
        with NWBHDF5IO(str(path), "w") as io:
            io.write(nwb)
        out = inspect_file(path)
        assert out["ok"] is True
        assert "nwb_institution" not in out  # honesty: absent stays absent
        assert "nwb_subject_id" not in out


class TestSurfaceHeatmap:
    def test_compute_heatmap_real_file(self, tmp_path):
        from obrian_desktop.controllers.recordings.spatial import SpatialController

        matrix = np.ones((40, 8), dtype=np.float32)
        matrix[10:20, :] = 5.0  # hot band
        _write_func_gii(tmp_path / "hot.func.gii", matrix)
        heat = SpatialController._compute_heatmap(str(tmp_path / "hot.func.gii"))
        assert len(heat) == 40
        assert max(heat) == pytest.approx(5.0, rel=0.01)
        assert min(heat) == pytest.approx(1.0, rel=0.01)

    def test_heatmap_bounded_for_dense_surfaces(self, tmp_path):
        from obrian_desktop.controllers.recordings.spatial import SpatialController

        rng = np.random.default_rng(0)
        _write_func_gii(tmp_path / "dense.func.gii", rng.standard_normal((6000, 4)))
        heat = SpatialController._compute_heatmap(
            str(tmp_path / "dense.func.gii"), max_vertices=1024
        )
        assert 0 < len(heat) <= 1025  # step rounding can add one

    def test_surface_properties(self, ctx, tmp_path):
        from obrian_desktop.controllers.recordings.session import RecordingSession
        from obrian_desktop.controllers.recordings.spatial import SpatialController

        session = RecordingSession()
        ctl = SpatialController(ctx, session)
        session.inspect = {"ok": True, "format": "gii", "n_channels": 500}
        assert ctl.surfaceAvailable is True
        assert ctl.surfaceVertices == 500
        session.inspect = {"ok": True, "format": "fif", "n_channels": 64}
        assert ctl.surfaceAvailable is False
        session.inspect = {"ok": True, "format": "fif", "has_positions": True}
        assert ctl.positionsAvailable is True
        assert ctl.spatialAvailable is True


class TestSurfaceTaskWiring:
    def test_session_change_computes_heatmap(self, ctx, tmp_path, qtbot):
        from obrian_desktop.controllers.recordings.session import RecordingSession
        from obrian_desktop.controllers.recordings.spatial import SpatialController

        matrix = np.abs(np.random.default_rng(0).standard_normal((30, 5))).astype(np.float32)
        _write_func_gii(tmp_path / "s.func.gii", matrix)

        session = RecordingSession()
        ctl = SpatialController(ctx, session)

        class FakeEntry:
            path = str(tmp_path / "s.func.gii")

        session.current = FakeEntry()
        session.inspect = {"ok": True, "format": "gii", "n_channels": 30}
        ctl.on_session_changed()
        assert ctl.surfaceLoading is True
        qtbot.waitUntil(lambda: not ctl.surfaceLoading, timeout=8000)
        assert len(ctl.surfaceHeatmap) == 30
        assert all(v > 0 for v in ctl.surfaceHeatmap)

    def test_non_surface_clears_heatmap(self, ctx, tmp_path):
        from obrian_desktop.controllers.recordings.session import RecordingSession
        from obrian_desktop.controllers.recordings.spatial import SpatialController

        session = RecordingSession()
        ctl = SpatialController(ctx, session)
        ctl._surface_heat = [1.0, 2.0]
        ctl._surface_path = "x"
        session.inspect = {"ok": True, "format": "fif"}
        ctl.on_session_changed()
        assert ctl.surfaceHeatmap == []

    def test_failed_heatmap_clears_state(self, ctx, tmp_path, qtbot):
        from obrian_desktop.controllers.recordings.session import RecordingSession
        from obrian_desktop.controllers.recordings.spatial import SpatialController

        session = RecordingSession()
        ctl = SpatialController(ctx, session)

        class FakeEntry:
            path = str(tmp_path / "missing.func.gii")  # load will fail

        session.current = FakeEntry()
        session.inspect = {"ok": True, "format": "gii", "n_channels": 10}
        ctl.on_session_changed()
        qtbot.waitUntil(lambda: not ctl.surfaceLoading, timeout=8000)
        assert ctl.surfaceHeatmap == []
