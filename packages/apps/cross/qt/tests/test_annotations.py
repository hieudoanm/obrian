import json

import numpy as np
import pytest
from obrian import BrainRecording

from obrian_desktop.core.preprocess import apply_ops
from obrian_desktop.core.preprocess_export import export_derivative


def _rec():
    return BrainRecording.from_array(
        np.random.default_rng(0).standard_normal((2, 2000)).astype("float32"),
        modality="eeg",
        sampling_rate=100.0,
        metadata={
            "annotations": [
                {"onset_s": 2.0, "duration_s": 0.5, "description": "early"},
                {"onset_s": 15.0, "duration_s": 1.0, "description": "late"},
            ]
        },
    )


def test_crop_shifts_annotations(tmp_path):
    out, _ = apply_ops(_rec(), [{"key": "crop", "params": {"start_s": 5.0, "stop_s": 12.0}}])
    anns = (out.metadata or {}).get("annotations")
    # 'early' at 2s is before crop → dropped; nothing else in [5,12)
    assert anns == []


def test_crop_keeps_overlapping(tmp_path):
    rec = BrainRecording.from_array(
        np.random.default_rng(0).standard_normal((2, 2000)).astype("float32"),
        modality="eeg",
        sampling_rate=100.0,
        metadata={"annotations": [{"onset_s": 8.0, "duration_s": 6.0, "description": "span"}]},
    )
    out, _ = apply_ops(rec, [{"key": "crop", "params": {"start_s": 5.0, "stop_s": 12.0}}])
    anns = (out.metadata or {}).get("annotations")
    assert len(anns) == 1 and anns[0]["onset_s"] == pytest.approx(3.0)
    assert anns[0]["duration_s"] == pytest.approx(4.0)  # clipped to window


def test_resample_scales_annotations(tmp_path):
    out, _ = apply_ops(_rec(), [{"key": "resample", "params": {"to_hz": 50.0}}])
    anns = (out.metadata or {}).get("annotations")
    assert anns[1]["onset_s"] == pytest.approx(7.5)
    assert anns[1]["duration_s"] == pytest.approx(0.5)


def test_export_sidecar_carries_adjusted_annotations(tmp_path):
    out, _ = apply_ops(_rec(), [{"key": "crop", "params": {"start_s": 5.0, "stop_s": 18.0}}])
    dest = export_derivative(out, tmp_path / "d.npy")
    sidecar = json.loads(dest.with_suffix(".npy.json").read_text())
    # 'early' dropped (before crop), 'late' kept at shifted time
    assert [a["description"] for a in sidecar["annotations"]] == ["late"]
    assert sidecar["annotations"][0]["onset_s"] == pytest.approx(10.0)
    # non-empty case
    rec2 = BrainRecording.from_array(
        np.random.default_rng(0).standard_normal((2, 2000)).astype("float32"),
        modality="eeg",
        sampling_rate=100.0,
        metadata={"annotations": [{"onset_s": 6.0, "duration_s": 1.0, "description": "x"}]},
    )
    out2, _ = apply_ops(rec2, [{"key": "crop", "params": {"start_s": 5.0, "stop_s": 18.0}}])
    dest2 = export_derivative(out2, tmp_path / "d2.npy")
    sc2 = json.loads(dest2.with_suffix(".npy.json").read_text())
    assert sc2["annotations"][0]["onset_s"] == pytest.approx(1.0)
    # reload restores annotations into metadata
    reloaded = BrainRecording.from_file(dest2)
    assert (reloaded.metadata or {}).get("annotations")[0]["onset_s"] == pytest.approx(1.0)


class TestAnnotationOps:
    def test_add_update_delete_cycle(self, state, tmp_path):
        f = tmp_path / "r.npy"
        np.save(f, np.zeros((2, 100)))
        entry = state.add_recording(f, modality="eeg")
        assert state.add_annotation("no-such-rec", 0.0, 1.0, "x") is None
        ann = state.add_annotation(entry.id, 0.5, 0.25, "stim")
        assert ann is not None and ann["onset_s"] == 0.5
        anns = state.annotations_for(entry.id)
        assert len(anns) == 1
        updated = state.update_annotation(entry.id, ann["id"], text="stim2")
        assert updated["text"] == "stim2"
        assert state.delete_annotation(entry.id, ann["id"])
        assert state.annotations_for(entry.id) == []

    def test_annotation_export_shape(self, state, tmp_path):
        f = tmp_path / "r.npy"
        np.save(f, np.zeros((2, 100)))
        entry = state.add_recording(f, modality="eeg")
        state.add_annotation(entry.id, 0.5, 0.25, "stim")
        exported = state.annotation_export(entry.id)
        assert isinstance(exported, dict)
