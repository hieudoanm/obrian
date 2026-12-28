"""Coverage for BrainRecording transforms, findings(), and format helpers.

These paths are pure NumPy/dict logic — no MNE or model weights required.
"""

import numpy as np
import pytest

from obrian.core.exceptions import RecordingValidationError, ValidationError
from obrian.data.formats import (
    _annotations,
    _guess_modality,
    _pick_channel_units,
    _pick_units,
)
from obrian.data.recording import BrainRecording


def _rec(**kw) -> BrainRecording:
    args = dict(data=np.zeros((2, 1000)), modality="eeg", sampling_rate=100.0)
    args.update(kw)
    return BrainRecording.from_array(**args)


# -- from_array validation ----------------------------------------------------


def test_from_array_rejects_non_array():
    with pytest.raises(RecordingValidationError, match="numpy.ndarray"):
        BrainRecording.from_array("nope", modality="eeg", sampling_rate=100.0)


def test_from_array_rejects_bad_ndim():
    with pytest.raises(RecordingValidationError, match="2-D, 3-D or 4-D"):
        BrainRecording.from_array(np.zeros(10), modality="eeg", sampling_rate=100.0)
    with pytest.raises(RecordingValidationError, match="2-D, 3-D or 4-D"):
        BrainRecording.from_array(np.zeros((1, 1, 1, 1, 1)), modality="eeg", sampling_rate=100.0)


def test_from_array_rejects_mismatched_metadata_lengths():
    base = dict(modality="eeg", sampling_rate=100.0)
    with pytest.raises(RecordingValidationError, match="channel_names"):
        BrainRecording.from_array(np.zeros((2, 10)), channel_names=["a"], **base)
    with pytest.raises(RecordingValidationError, match="channel_types"):
        BrainRecording.from_array(np.zeros((2, 10)), channel_types=["eeg"], **base)
    with pytest.raises(RecordingValidationError, match="channel_units"):
        BrainRecording.from_array(np.zeros((2, 10)), channel_units=["V"], **base)
    with pytest.raises(RecordingValidationError, match="channel_positions"):
        BrainRecording.from_array(np.zeros((2, 10)), channel_positions=[[0.0, 0.0, 0.0]], **base)


def test_from_array_accepts_full_metadata():
    rec = _rec(
        channel_names=["fp1", "fp2"],
        channel_types=["eeg", "eeg"],
        channel_units=["V", "V"],
        channel_positions=[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
        units="V",
        metadata={"custom": 1},
    )
    assert rec.channel_names == ["fp1", "fp2"]
    assert rec.channel_units == ["V", "V"]
    assert rec.channel_positions[1] == [1.0, 0.0, 0.0]
    assert rec.metadata["custom"] == 1
    assert rec.metadata["shape"] == [2, 1000]


# -- properties / info ---------------------------------------------------------


def test_properties_array_backed():
    rec = _rec(channel_names=["a", "b"])
    assert rec.n_channels == 2
    assert rec.n_samples == 1000
    assert rec.duration == pytest.approx(10.0)
    assert rec.shape == (2, 1000)
    assert rec.dtype == "float64"
    assert rec.is_loaded
    assert rec.source is None


def test_properties_metadata_only():
    rec = BrainRecording(
        data="/tmp/x.fif",
        modality="eeg",
        metadata={"n_times": 500, "duration_s": 2.5, "shape": [4, 500], "dtype": "float32"},
        source_path="/tmp/x.fif",
        source_format="fif",
    )
    assert rec.n_channels == 4
    assert rec.n_samples == 500
    assert rec.duration == 2.5
    assert rec.shape == (4, 500)
    assert rec.dtype == "float32"
    assert not rec.is_loaded
    assert str(rec.source) == "/tmp/x.fif"


def test_properties_unknown():
    rec = BrainRecording(data="blob", modality="eeg")
    assert rec.n_samples is None
    assert rec.duration is None
    assert rec.shape is None
    assert rec.dtype is None
    assert not rec.is_loaded


def test_info_summary():
    info = _rec(channel_names=["a", "b"], units="V").info()
    assert info["modality"] == "eeg"
    assert info["n_channels"] == 2
    assert info["n_samples"] == 1000
    assert info["duration_s"] == pytest.approx(10.0)
    assert info["units"] == "V"
    assert info["channel_names"] == ["a", "b"]


# -- findings / validate --------------------------------------------------------


def test_findings_clean_recording():
    assert _rec(channel_names=["a", "b"]).findings() == []


def test_findings_no_data():
    rec = BrainRecording(data=None, modality="eeg")
    fields = {f.field for f in rec.findings()}
    assert "data" in fields


def test_findings_bad_modality_and_rates():
    rec = BrainRecording(data=np.zeros((1, 4)), modality="bogus", sampling_rate=-1.0)
    findings = rec.findings()
    assert any(f.field == "modality" and f.severity == "error" for f in findings)
    assert any(f.field == "sampling_rate" and f.severity == "error" for f in findings)


def test_findings_unknown_sampling_rate_warns():
    rec = BrainRecording(data="x", modality="eeg")
    assert any(f.field == "sampling_rate" for f in rec.findings())


def test_findings_zero_channels():
    rec = BrainRecording(data=np.zeros((0, 10)), modality="eeg", sampling_rate=100.0)
    assert any(f.field == "channels" and f.severity == "error" for f in rec.findings())


def test_findings_field_length_mismatch_and_dup_names():
    rec = BrainRecording(
        data=np.zeros((2, 10)),
        modality="eeg",
        sampling_rate=100.0,
        channel_names=["a", "a"],
        channel_types=["eeg", "eeg", "eeg"],
    )
    findings = rec.findings()
    assert any(f.field == "channel_types" for f in findings)
    assert any(f.field == "channel_names" for f in findings)


def test_findings_non_numeric_and_nan_dtype():
    rec = BrainRecording.from_array(
        np.array([["a", "b", "c"]]), modality="eeg", sampling_rate=100.0
    )
    assert any(f.field == "dtype" for f in rec.findings())
    rec_nan = _rec(data=np.full((2, 10), np.nan))
    assert any(f.field == "data" for f in rec_nan.findings())


def test_validate_raises_on_field_mismatch():
    rec = BrainRecording(
        data=np.zeros((2, 10)),
        modality="eeg",
        sampling_rate=100.0,
        channel_types=["eeg"],
    )
    with pytest.raises(RecordingValidationError, match="channel_types"):
        rec.validate()


def test_validate_raises_on_bad_modality():
    rec = BrainRecording(data=np.zeros((1, 4)), modality="bogus")
    with pytest.raises(RecordingValidationError, match="Unknown modality"):
        rec.validate()


# -- resample ------------------------------------------------------------------


def test_resample_fft_scales_annotations():
    rec = _rec(
        metadata={
            "annotations": [
                {"onset_s": 2.0, "duration_s": 1.0, "description": "a"},
                {"onset_s": 5.0, "duration_s": 0.5, "description": "b"},
            ]
        }
    )
    out = rec.resample(50.0)
    anns = out.metadata["annotations"]
    assert anns[0]["onset_s"] == pytest.approx(1.0)
    assert anns[0]["duration_s"] == pytest.approx(0.5)
    assert anns[1]["onset_s"] == pytest.approx(2.5)
    assert out.metadata["operations"][-1]["op"] == "resample"


def test_resample_polyphase_and_no_annotations():
    rec = _rec()
    out = rec.resample(200.0, method="polyphase")
    assert "annotations" not in out.metadata
    assert out.metadata["operations"][-1]["method"] == "polyphase"


def test_resample_rejects_bad_method_and_file_backed():
    rec = _rec()
    with pytest.raises(RecordingValidationError, match="Unknown resample method"):
        rec.resample(50.0, method="bogus")
    file_rec = BrainRecording(data="/tmp/x.npy", modality="eeg", sampling_rate=100.0)
    with pytest.raises(RecordingValidationError, match="requires array-backed"):
        file_rec.resample(50.0)
    no_sr = BrainRecording(data=np.zeros((1, 10)), modality="eeg")
    with pytest.raises(RecordingValidationError, match="sampling_rate is unknown"):
        no_sr.resample(50.0)


# -- select_channels -------------------------------------------------------------


def test_select_channels_subsets_everything():
    rec = _rec(
        data=np.zeros((3, 1000)),
        channel_names=["a", "b", "c"],
        channel_types=["eeg", "eeg", "eeg"],
        channel_units=["V", "V", "V"],
    )
    out = rec.select_channels(["c", "a"])
    assert out.channel_names == ["c", "a"]
    assert out.data.shape == (2, 1000)
    assert out.channel_types == ["eeg", "eeg"]
    assert out.channel_units == ["V", "V"]
    assert np.allclose(out.data[0], rec.data[2])
    assert np.allclose(out.data[1], rec.data[0])


def test_select_channels_errors():
    rec = _rec(channel_names=["a", "b"])
    with pytest.raises(RecordingValidationError, match="Unknown channel"):
        rec.select_channels(["a", "zzz"])
    nameless = BrainRecording(data=np.zeros((2, 10)), modality="eeg")
    with pytest.raises(RecordingValidationError, match="channel_names"):
        nameless.select_channels(["a"])
    file_rec = BrainRecording(data="x", modality="eeg", channel_names=["a"])
    with pytest.raises(RecordingValidationError, match="requires array-backed"):
        file_rec.select_channels(["a"])


# -- crop + annotation re-timing ---------------------------------------------------


def _annotated_rec() -> BrainRecording:
    return _rec(
        metadata={
            "annotations": [
                {"onset_s": 1.0, "duration_s": 1.0, "description": "before"},
                {"onset_s": 4.0, "duration_s": 2.0, "description": "inside"},
                {"onset_s": 7.0, "duration_s": 5.0, "description": "spill"},
                {"onset_s": 9.5, "duration_s": 1.0, "description": "after"},
            ]
        }
    )


def test_crop_shifts_clips_and_drops_annotations():
    out = _annotated_rec().crop(3.0, 8.0)
    assert out.data.shape == (2, 500)
    anns = out.metadata["annotations"]
    assert [a["description"] for a in anns] == ["inside", "spill"]
    inside, spill = anns
    assert inside["onset_s"] == pytest.approx(1.0)
    assert inside["duration_s"] == pytest.approx(2.0)
    assert spill["onset_s"] == pytest.approx(4.0)
    assert spill["duration_s"] == pytest.approx(1.0)  # clipped to window end


def test_crop_without_stop_keeps_tail():
    out = _annotated_rec().crop(5.0)
    anns = out.metadata["annotations"]
    assert [a["description"] for a in anns] == ["inside", "spill", "after"]
    assert anns[0]["onset_s"] == pytest.approx(0.0)  # clipped to window start
    assert anns[1]["onset_s"] == pytest.approx(2.0)
    assert anns[2]["onset_s"] == pytest.approx(4.5)


def test_crop_errors():
    rec = _rec()
    with pytest.raises(RecordingValidationError, match="Empty crop"):
        rec.crop(5.0, 5.0)
    with pytest.raises(RecordingValidationError, match="Empty crop"):
        rec.crop(50.0)
    file_rec = BrainRecording(data="x", modality="eeg", sampling_rate=100.0)
    with pytest.raises(RecordingValidationError, match="requires array-backed"):
        file_rec.crop(0.0, 1.0)
    no_sr = BrainRecording(data=np.zeros((1, 10)), modality="eeg")
    with pytest.raises(RecordingValidationError, match="sampling_rate is unknown"):
        no_sr.crop(0.0, 1.0)


def test_crop_without_annotations_leaves_metadata_clean():
    out = _rec().crop(0.0, 5.0)
    assert "annotations" not in out.metadata
    assert out.metadata["operations"][-1]["op"] == "crop"


# -- MNE annotation extraction (stubbed — no mne needed) -------------------------


class _FakeAnnotations:
    def __init__(self, onset, duration, description):
        self.onset = onset
        self.duration = duration
        self.description = description

    def __len__(self):
        return len(self.onset)


class _FakeRaw:
    def __init__(self, ann):
        self.annotations = ann


def _ann_stub():
    class _List:
        def __init__(self, values):
            self._v = values

        def __len__(self):
            return len(self._v)

        def tolist(self):
            return list(self._v)

    return _FakeRaw(_FakeAnnotations(_List([1.5, 4.0]), _List([0.5, 2.0]), _List(["stim", "resp"])))


def test_annotations_stubbed_mne_shape():
    anns = _annotations(_ann_stub())
    assert anns == [
        {"onset_s": 1.5, "duration_s": 0.5, "description": "stim"},
        {"onset_s": 4.0, "duration_s": 2.0, "description": "resp"},
    ]


def test_annotations_empty_and_broken():
    class _Empty:
        def __len__(self):
            return 0

    class _RawEmpty:
        annotations = _Empty()

    assert _annotations(_RawEmpty()) == []
    assert _annotations(object()) == []  # no .annotations -> exception -> []


def test_ann_meta_and_modality_guesses():
    meta = BrainRecording._ann_meta(_ann_stub())
    assert meta["annotations"][0]["description"] == "stim"
    assert BrainRecording._ann_meta(object()) == {}
    assert _guess_modality(["eeg"]) == "eeg"
    assert _guess_modality(["seeg", "ecog"]) == "ieeg"
    assert _guess_modality(["mag", "grad"]) == "meg"
    assert _guess_modality(["hbo", "hbr"]) == "fnirs"
    assert _guess_modality(["fnirs_od"]) == "fnirs"


def test_pick_units_edges():
    assert _pick_channel_units(["eeg", "mag", "weird"]) == ["V", "T", "unknown"]
    assert _pick_units(["V", "V"]) == "V"
    assert _pick_units(["V", "T"]) is None
    assert _pick_units(["V", "unknown"]) is None
    assert _pick_units([]) is None


# -- load_recording dispatch + sidecar edges -------------------------------------


def test_load_recording_rejects_unsupported_neuroimaging(tmp_path):
    from obrian.data.formats import load_recording

    # NIfTI is now supported — corrupt bytes fail as unparseable when
    # nibabel is installed, or as a missing-dependency hint when it is not.
    # Both are honest ValidationErrors; the unsupported-format path is gone.
    f = tmp_path / "vol.nii.gz"
    f.write_bytes(b"x")
    with pytest.raises(ValidationError, match="Cannot read NIfTI|requires nibabel"):
        load_recording(f)
    # GIFTI surfaces and other neuroimaging formats remain unsupported.
    g = tmp_path / "surf.gii"
    g.write_bytes(b"x")
    with pytest.raises(ValidationError, match="GIFTI"):
        load_recording(g)


def test_load_recording_rejects_unknown_extension(tmp_path):
    from obrian.data.formats import load_recording

    f = tmp_path / "data.xyz"
    f.write_bytes(b"x")
    with pytest.raises(ValidationError, match="Unsupported file format"):
        load_recording(f)


def test_load_numpy_corrupt_file(tmp_path):
    from obrian.data.formats import load_recording

    f = tmp_path / "bad.npy"
    f.write_bytes(b"not a npy file")
    with pytest.raises(ValidationError, match="Cannot read NumPy"):
        load_recording(f)


def test_load_numpy_sidecar_type_and_length_errors(tmp_path):
    import json

    import numpy as np

    from obrian.data.formats import load_recording

    arr = np.zeros((2, 10))
    f = tmp_path / "rec.npy"
    np.save(f, arr)

    # non-string modality in sidecar
    (tmp_path / "rec.npy.json").write_text(json.dumps({"modality": 123}))
    with pytest.raises(ValidationError, match="'modality' must be a string"):
        load_recording(f)

    # channel_names not a list of strings
    (tmp_path / "rec.npy.json").write_text(json.dumps({"channel_names": "ab"}))
    with pytest.raises(ValidationError, match="'channel_names' must be a list"):
        load_recording(f)

    # channel_units length mismatch
    (tmp_path / "rec.npy.json").write_text(json.dumps({"channel_units": ["V"]}))
    with pytest.raises(ValidationError, match="channel_units"):
        load_recording(f)

    # valid sidecar loads
    (tmp_path / "rec.npy.json").write_text(
        json.dumps({"sampling_rate": 250.0, "modality": "eeg", "channel_names": ["x", "y"]})
    )
    rec = load_recording(f)
    assert rec.sampling_rate == 250.0
    assert rec.channel_names == ["x", "y"]


def test_empty_modality_rejected():
    with pytest.raises(RecordingValidationError, match="non-empty string"):
        BrainRecording.from_array(np.zeros((1, 4)), modality="", sampling_rate=100.0)
    with pytest.raises(RecordingValidationError, match="non-empty string"):
        BrainRecording.from_array(np.zeros((1, 4)), modality=None, sampling_rate=100.0)
