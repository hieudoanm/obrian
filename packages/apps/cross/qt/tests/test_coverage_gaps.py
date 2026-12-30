"""Coverage-gap tests — pure-logic modules and simple controller slots."""

from __future__ import annotations

import json
import zipfile

import numpy as np
import pytest

pytestmark = pytest.mark.usefixtures("obrian_home")


class TestNpzSelection:
    def test_inventory_reports_all_arrays(self, tmp_path):
        path = tmp_path / "multi.npz"
        np.savez(path, signal=np.zeros((2, 100)), noise=np.ones((3, 50)))
        from obrian_desktop.core.npz import npz_inventory

        inv = npz_inventory(path)
        assert inv["signal"] == ((2, 100), "float64")
        assert inv["noise"] == ((3, 50), "float64")

    def test_explicit_key_selects(self, tmp_path):
        path = tmp_path / "multi.npz"
        np.savez(path, signal=np.zeros((2, 10)), other=np.ones((2, 10)))
        from obrian_desktop.core.npz import select_array

        arr = select_array(path, key="signal")
        assert arr.shape == (2, 10)
        assert np.allclose(arr, 0)

    def test_missing_key_listed(self, tmp_path):
        path = tmp_path / "multi.npz"
        np.savez(path, a=np.zeros(3), b=np.zeros(3))
        from obrian_desktop.core.npz import select_array

        with pytest.raises(ValueError, match="not found"):
            select_array(path, key="nope")

    def test_single_array_unambiguous(self, tmp_path):
        path = tmp_path / "one.npz"
        np.savez(path, only=np.zeros((2, 5)))
        from obrian_desktop.core.npz import select_array

        assert select_array(path).shape == (2, 5)

    def test_multi_array_ambiguous_lists_inventory(self, tmp_path):
        path = tmp_path / "multi.npz"
        np.savez(path, a=np.zeros((2, 5)), b=np.ones((3, 4)))
        from obrian_desktop.core.npz import AmbiguousArrayError, select_array

        with pytest.raises(AmbiguousArrayError, match="2 arrays"):
            select_array(path)

    def test_sidecar_key_disambiguates(self, tmp_path):
        path = tmp_path / "multi.npz"
        np.savez(path, signal=np.zeros((2, 5)), noise=np.ones((2, 5)))
        path.with_suffix(".npz.json").write_text(json.dumps({"array": "signal"}))
        from obrian_desktop.core.npz import select_array

        arr = select_array(path)
        assert np.allclose(arr, 0)

    def test_array_meta_for_multi(self, tmp_path):
        path = tmp_path / "multi.npz"
        np.savez(path, a=np.zeros((2, 5)))
        from obrian_desktop.core.npz import array_meta

        meta = array_meta(path)
        assert meta["arrays"]["a"]["shape"] == [2, 5]

    def test_array_meta_empty_for_npy(self, tmp_path):
        path = tmp_path / "one.npy"
        np.save(path, np.zeros(3))
        from obrian_desktop.core.npz import array_meta

        assert array_meta(path) == {}


class TestBundles:
    def test_result_arrays_extracts_ndarrays(self):
        from obrian_desktop.core.bundles import result_arrays

        result = type(
            "R",
            (),
            {"output": {"embeddings": np.zeros((2, 3)), "label": "not-array"}},
        )()
        arrays = result_arrays(result)
        assert list(arrays) == ["embeddings"]
        assert arrays["embeddings"].shape == (2, 3)

    def test_result_arrays_bare_array_output(self):
        from obrian_desktop.core.bundles import result_arrays

        result = type("R", (), {"output": np.zeros(4)})()
        arrays = result_arrays(result)
        assert arrays["output"].shape == (4,)

    def test_load_bundle_invalid_raises(self, tmp_path):
        from obrian_desktop.core.bundles import load_bundle

        bad = tmp_path / "bad.obrian"
        with zipfile.ZipFile(bad, "w") as zf:
            zf.writestr("random.txt", "x")
        with pytest.raises(Exception, match="Invalid"):
            load_bundle(bad)


class TestIntegritySlots:
    def test_prune_missing_reports_count(self, ctx, tmp_path):
        from obrian_desktop.controllers.recordings.integrity import IntegrityController

        session = type(
            "S",
            (),
            {
                "notify": lambda self: None,
                "errorOccurred": type("E", (), {"emit": lambda self, m: None})(),
            },
        )()
        ctrl = IntegrityController(ctx, session)
        n_before = len(ctx.state.recordings)
        ctrl.pruneMissing()
        assert len(ctx.state.recordings) <= n_before

    def test_relink_missing_entry_returns_false(self, ctx):
        from obrian_desktop.controllers.recordings.integrity import IntegrityController

        session = type(
            "S",
            (),
            {
                "notify": lambda self: None,
                "errorOccurred": type("E", (), {"emit": lambda self, m: None})(),
            },
        )()
        ctrl = IntegrityController(ctx, session)
        assert ctrl.relinkRecording("no-such-id", "/nowhere.npy") is False

    def test_storage_info_shape(self, ctx):
        from obrian_desktop.controllers.recordings.integrity import IntegrityController

        session = type("S", (), {"notify": lambda self: None})()
        ctrl = IntegrityController(ctx, session)
        info = ctrl.storageInfo()
        assert isinstance(info, dict)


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
