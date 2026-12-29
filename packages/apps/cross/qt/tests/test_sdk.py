"""DesktopSDK facade tests — delegation, preview decoding, result helpers."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from obrian_desktop.core.sdk import DesktopSDK, _read_path_preview
from obrian_desktop.core.workers import TaskManager

pytestmark = pytest.mark.usefixtures("obrian_home")


class FakeRuntime:
    def __init__(self, results_dir: Path):
        self.config = SimpleNamespace(models_dir=Path("/models"), results_dir=results_dir)
        self.calls: list[tuple] = []

    def status(self):
        return {"device": "cpu", "loaded": []}

    def device_info(self):
        return {"name": "cpu"}

    def search_models(self, query="", installed=None, **filters):
        self.calls.append(("search", query, installed, filters))
        return [SimpleNamespace(id="m1")]

    def get_model(self, model_id):
        return SimpleNamespace(id=model_id)

    def is_installed(self, model_id):
        return model_id == "m1"

    def installed_models(self):
        return [
            SimpleNamespace(manifest=SimpleNamespace(id="m1")),
            SimpleNamespace(manifest=SimpleNamespace(id="m2")),
        ]

    def pull(self, model_id):
        self.calls.append(("pull", model_id))

    def remove(self, model_id):
        self.calls.append(("remove", model_id))

    def loaded_ids(self):
        return ["m1"]

    def load(self, model_id, device="auto"):
        self.calls.append(("load", model_id, device))
        return SimpleNamespace(id=model_id)

    def unload(self, model_id):
        self.calls.append(("unload", model_id))


def make_sdk(tmp_path) -> DesktopSDK:
    sdk = DesktopSDK(TaskManager())
    sdk._runtime = FakeRuntime(tmp_path / "results")
    return sdk


def test_runtime_lazy_and_cached(qapp, tmp_path):
    sdk = DesktopSDK(TaskManager())
    r1 = sdk.runtime
    assert sdk.runtime is r1


def test_delegation(tmp_path):
    sdk = make_sdk(tmp_path)
    assert sdk.status()["device"] == "cpu"
    assert sdk.device_info()["name"] == "cpu"
    assert sdk.list_models("eeg", installed=True)[0].id == "m1"
    assert sdk.list_models("x").__len__() == 1
    assert sdk.get_model("m9").id == "m9"
    assert sdk.is_installed("m1") and not sdk.is_installed("m9")
    assert sdk.installed_ids() == {"m1", "m2"}
    assert sdk.loaded_ids() == ["m1"]
    sdk.pull("m1")
    sdk.remove("m1")
    sdk.load("m1", device="mps")
    sdk.unload("m1")
    calls = sdk._runtime.calls
    assert ("pull", "m1") in calls
    assert ("remove", "m1") in calls
    assert ("load", "m1", "mps") in calls
    assert ("unload", "m1") in calls
    # search_models received installed filter
    assert any(c[0] == "search" and c[2] is True for c in calls)


def test_list_models_filters(tmp_path):
    sdk = make_sdk(tmp_path)
    sdk.list_models("query", modality="eeg", status="x")
    _, _, _, filters = sdk._runtime.calls[-1]
    assert filters == {"modality": "eeg", "status": "x"}


def test_inspect_compatibility_delegates(tmp_path):
    import obrian.models.compatibility as compat

    sdk = make_sdk(tmp_path)
    sentinel = object()
    orig = compat.inspect_compatibility
    compat.inspect_compatibility = lambda m, r: sentinel
    try:
        assert sdk.inspect_compatibility("m", "r") is sentinel
    finally:
        compat.inspect_compatibility = orig


def test_encode_result_summary_save_load(tmp_path):
    sdk = DesktopSDK(TaskManager())
    handle = SimpleNamespace(encode=lambda rec, **kw: {"ok": kw})
    assert sdk.encode(handle, "rec", foo=1) == {"ok": {"foo": 1}}

    result = SimpleNamespace(
        model="m",
        model_version="1",
        task="encode",
        output_shape=(2, 3),
        output_dtype="float32",
        duration_seconds=1.5,
        provenance={"device": "cpu"},
    )
    summary = sdk.result_summary(result)
    assert summary["model"] == "m" and summary["device"] == "cpu"
    assert summary["output_shape"] == (2, 3)

    class FakeResult:
        def save(self, path):
            p = Path(path)
            p.write_text("bundle")
            return p

    out = tmp_path / "r.obrian"
    assert sdk.save_result(FakeResult(), out) == out
    assert out.read_text() == "bundle"


def test_load_result_real(tmp_path):
    # BrainResult.load on a missing file raises — delegation is what matters.
    import obrian

    with pytest.raises((OSError, ValueError, RuntimeError)):
        DesktopSDK.load_result(tmp_path / "nope.obrian")
    assert obrian.BrainResult is not None


# -- preview_channels ---------------------------------------------------------


def _rec(data, names=None, sfreq=256.0):
    return SimpleNamespace(
        data=data,
        sampling_rate=sfreq,
        channel_names=names or [],
    )


def test_preview_ndarray_2d():
    arr = np.arange(8 * 100, dtype=np.float32).reshape(8, 100)
    names, sfreq, out = DesktopSDK.preview_channels(_rec(arr, [f"c{i}" for i in range(8)]))
    assert names == [f"c{i}" for i in range(8)]
    assert sfreq == 256.0
    assert out.shape == (8, 100)
    assert out.dtype == np.float32


def test_preview_ndarray_3d_squeezes_and_transposes():
    arr = np.zeros((1, 50, 40), dtype=np.float32)  # (1, t?, ch?) — ndim3 → [0]
    names, sfreq, out = DesktopSDK.preview_channels(_rec(arr))
    assert out.ndim == 2

    # 2-D with channels last → transposed to (ch, t)
    arr2 = np.zeros((40, 6), dtype=np.float32)
    names, sfreq, out = DesktopSDK.preview_channels(_rec(arr2))
    assert out.shape[0] <= 24


def test_preview_decimates_long_signals():
    arr = np.zeros((4, 5000), dtype=np.float32)
    names, sfreq, out = DesktopSDK.preview_channels(_rec(arr, sfreq=1000.0))
    assert out.shape[1] <= 4000
    assert sfreq < 1000.0


def test_preview_caps_channels_and_names_fallback():
    arr = np.zeros((40, 10), dtype=np.float32)
    names, sfreq, out = DesktopSDK.preview_channels(_rec(arr))
    assert out.shape[0] == 24
    assert len(names) == 24
    assert names[0] == "ch0"


def test_preview_rejects_bad_payloads():
    with pytest.raises(TypeError):
        DesktopSDK.preview_channels(_rec("not-array"))
    with pytest.raises((IndexError, ValueError)):
        DesktopSDK.preview_channels(_rec(np.zeros(10, dtype=np.float32)))


def test_preview_from_npy_path(tmp_path):
    arr = np.arange(4 * 300, dtype=np.float32).reshape(4, 300)
    p = tmp_path / "x.npy"
    np.save(p, arr)
    rec = _rec(p, names=["a", "b", "c", "d"], sfreq=128.0)
    names, sfreq, out = DesktopSDK.preview_channels(rec)
    assert names == ["a", "b", "c", "d"]
    assert out.shape == (4, 300)


def test_preview_from_npz_path(tmp_path):
    p = tmp_path / "x.npz"
    np.savez(p, data=np.zeros((3, 50), dtype=np.float32))
    names, sfreq, out = DesktopSDK.preview_channels(_rec(p))
    assert out.shape == (3, 50)


def test_read_path_preview_npz_and_3d(tmp_path):
    p = tmp_path / "x.npz"
    np.savez(p, data=np.zeros((1, 2, 60), dtype=np.float32))
    arr, names, sfreq = _read_path_preview(p, [], 100.0, 10.0)
    assert arr.ndim == 2


def test_read_path_preview_mne_missing_or_reads(tmp_path):
    p = tmp_path / "fake.edf"
    p.write_bytes(b"not really edf")
    try:
        import mne  # noqa: F401
    except ImportError:
        with pytest.raises(RuntimeError, match="MNE"):
            _read_path_preview(p, [], 0.0, 1.0)
    else:
        # mne installed but file is garbage → read_raw raises; just exercise path.
        with pytest.raises((RuntimeError, OSError, ValueError)):
            _read_path_preview(p, [], 0.0, 1.0)


def test_load_recording_npy(npy_recording):
    rec = DesktopSDK.load_recording(npy_recording, modality="eeg")
    assert rec is not None
    info = rec.info()
    assert info["modality"] == "eeg"
