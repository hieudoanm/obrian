import json

import numpy as np
import pytest

from obrian.core.exceptions import ValidationError
from obrian.data.formats import (
    _guess_modality,
    _pick_channel_units,
    _pick_units,
    load_recording,
    validate_recording,
)
from obrian.data.recording import BrainRecording


def test_load_npy_2d(tmp_path):
    f = tmp_path / "rec.npy"
    np.save(f, np.random.randn(4, 100).astype("float32"))
    rec = load_recording(f)
    assert rec.source_format == "numpy"
    assert rec.modality == "eeg"
    assert rec.channel_names == [f"ch{i}" for i in range(4)]
    assert rec.metadata["shape"] == [4, 100]
    assert rec.sampling_rate is None


def test_load_npy_modality_override_and_sidecar(tmp_path):
    f = tmp_path / "rec.npy"
    np.save(f, np.random.randn(2, 3, 50).astype("float32"))
    f.with_suffix(".npy.json").write_text(json.dumps({"sampling_rate": 250.0}))
    rec = load_recording(f, modality="meg")
    assert rec.modality == "meg"
    assert rec.sampling_rate == 250.0
    assert rec.channel_names == [f"ch{i}" for i in range(3)]


def test_load_npz(tmp_path):
    f = tmp_path / "rec.npz"
    np.savez(f, data=np.zeros((3, 20), dtype="float32"))
    rec = load_recording(f)
    assert rec.metadata["shape"] == [3, 20]


def test_load_unsupported_format(tmp_path):
    f = tmp_path / "rec.txt"
    f.write_text("nope")
    with pytest.raises(ValidationError, match="Unsupported file format"):
        load_recording(f)


def test_load_npy_bad_ndim(tmp_path):
    f = tmp_path / "rec.npy"
    np.save(f, np.zeros(10, dtype="float32"))
    with pytest.raises(ValidationError, match="2D, 3D or 4D"):
        load_recording(f)


def test_load_mne_fif(tmp_path):
    mne = pytest.importorskip("mne")
    raw = mne.io.RawArray(
        np.random.randn(3, 100).astype("float32") * 1e-6,
        mne.create_info(["Fp1", "Fp2", "Cz"], 250.0, "eeg"),
    )
    f = tmp_path / "rec_raw.fif"
    raw.save(f, overwrite=True, verbose="ERROR")
    rec = load_recording(f)
    assert rec.source_format == "fif"
    assert rec.modality == "eeg"
    assert rec.sampling_rate == pytest.approx(250.0)
    assert set(rec.channel_names) == {"Fp1", "Fp2", "Cz"}


def test_guess_modality():
    assert _guess_modality(["eeg"]) == "eeg"
    assert _guess_modality(["mag", "grad"]) == "meg"
    assert _guess_modality(["seeg"]) == "ieeg"
    assert _guess_modality(["ecog"]) == "ieeg"
    assert _guess_modality(["fnirs_od", "eeg"]) == "fnirs"
    assert _guess_modality([]) == "eeg"


def test_pick_channel_units_fnirs():
    # Optical density and haemoglobin concentration are different units.
    units = _pick_channel_units(["fnirs_od", "hbo", "hbr", "fnirs_cw_amplitude"])
    assert units == ["OD", "M", "M", "V"]
    assert _pick_channel_units(["eeg", "seeg"]) == ["V", "V"]
    assert _pick_channel_units(["mag", "grad"]) == ["T", "T/m"]


def test_pick_units_scalar_summary():
    assert _pick_units(["V", "V"]) == "V"
    assert _pick_units(["OD", "M"]) is None  # mixed fNIRS -> no scalar claim
    assert _pick_units(["unknown", "V", "V"]) is None
    assert _pick_units(["V", "V", "V"]) == "V"
    assert _pick_units([]) is None


def test_validate_recording():
    rec = BrainRecording(data=np.zeros((1, 10)), modality="eeg")
    validate_recording(rec)
    for bad in (-1.0, 0.0, float("nan"), float("inf")):
        with pytest.raises(ValidationError, match="sampling rate"):
            validate_recording(
                BrainRecording(data=np.zeros((1, 10)), modality="eeg", sampling_rate=bad)
            )
    with pytest.raises(ValidationError, match="no data"):
        validate_recording(BrainRecording(data=None, modality="eeg"))


# -- NumPy sidecar metadata ---------------------------------------------------


def test_sidecar_full_metadata(tmp_path):
    f = tmp_path / "rec.npy"
    np.save(f, np.random.randn(3, 100).astype("float32"))
    f.with_suffix(".npy.json").write_text(
        json.dumps(
            {
                "sampling_rate": 256.0,
                "modality": "meg",
                "units": "T",
                "channel_names": ["MLC11", "MLC12", "MLC13"],
            }
        )
    )
    rec = load_recording(f)
    assert rec.modality == "meg"
    assert rec.sampling_rate == 256.0
    assert rec.units == "T"
    assert rec.channel_names == ["MLC11", "MLC12", "MLC13"]


def test_sidecar_explicit_modality_wins(tmp_path):
    f = tmp_path / "rec.npy"
    np.save(f, np.zeros((2, 50), dtype="float32"))
    f.with_suffix(".npy.json").write_text(json.dumps({"modality": "meg"}))
    rec = load_recording(f, modality="eeg")
    assert rec.modality == "eeg"


def test_sidecar_malformed_json(tmp_path):
    f = tmp_path / "rec.npy"
    np.save(f, np.zeros((2, 50), dtype="float32"))
    f.with_suffix(".npy.json").write_text("{not json")
    with pytest.raises(ValidationError, match="Invalid JSON"):
        load_recording(f)


def test_sidecar_invalid_sampling_rate(tmp_path):
    for bad in (0, -5, "fast", None):
        f = tmp_path / f"rec{bad}.npy"
        np.save(f, np.zeros((2, 50), dtype="float32"))
        f.with_suffix(".npy.json").write_text(json.dumps({"sampling_rate": bad}))
        with pytest.raises(ValidationError, match="sampling_rate"):
            load_recording(f)


def test_sidecar_channel_names_length_mismatch(tmp_path):
    f = tmp_path / "rec.npy"
    np.save(f, np.zeros((4, 50), dtype="float32"))
    f.with_suffix(".npy.json").write_text(json.dumps({"channel_names": ["a", "b"]}))
    with pytest.raises(ValidationError, match="channel_names"):
        load_recording(f)


def test_sidecar_non_object(tmp_path):
    f = tmp_path / "rec.npy"
    np.save(f, np.zeros((2, 50), dtype="float32"))
    f.with_suffix(".npy.json").write_text("[1, 2, 3]")
    with pytest.raises(ValidationError, match="JSON object"):
        load_recording(f)


# -- fNIRS channel types -------------------------------------------------------


def test_load_mne_fnirs_units(tmp_path):
    mne = pytest.importorskip("mne")
    info = mne.create_info(["S1_D1", "S2_D1", "S3_D2"], 100.0, ["fnirs_od", "hbo", "hbr"])
    raw = mne.io.RawArray(np.random.randn(3, 200).astype("float32"), info)
    f = tmp_path / "fnirs_raw.fif"
    raw.save(f, overwrite=True, verbose="ERROR")
    rec = load_recording(f)
    assert rec.modality == "fnirs"
    assert rec.channel_units == ["OD", "M", "M"]
    assert rec.units is None  # mixed -> no scalar claim
    assert rec.channel_types == ["fnirs_od", "hbo", "hbr"]


def test_load_mne_fnirs_cw_amplitude(tmp_path):
    mne = pytest.importorskip("mne")
    info = mne.create_info(["S1_D1"], 100.0, ["fnirs_cw_amplitude"])
    raw = mne.io.RawArray(np.random.randn(1, 100).astype("float32"), info)
    f = tmp_path / "fnirs_cw.fif"
    raw.save(f, overwrite=True, verbose="ERROR")
    rec = load_recording(f)
    assert rec.modality == "fnirs"
    assert rec.channel_units == ["V"]  # FIFF_UNIT_V, not optical density
    assert rec.units == "V"
