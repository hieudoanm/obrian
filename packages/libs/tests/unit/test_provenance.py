import json

from obrian.core.provenance import collect_provenance, write_provenance


def test_collect_provenance_fields():
    prov = collect_provenance(
        model_id="universal-brain-base",
        model_version="latest",
        checkpoint_hash={"weights.bin": "abc123"},
        device="cpu",
        input_format="fif",
        modality="eeg",
        sampling_rate=250.0,
        preprocessing={"resample": True},
        inference_params={"batch": 4},
    )
    assert prov["model_id"] == "universal-brain-base"
    assert prov["checkpoint_hash"] == {"weights.bin": "abc123"}
    assert prov["device"] == "cpu"
    assert prov["input_format"] == "fif"
    assert prov["modality"] == "eeg"
    assert prov["sampling_rate"] == 250.0
    assert prov["preprocessing"] == {"resample": True}
    assert prov["inference_params"] == {"batch": 4}
    assert prov["timestamp"]
    assert prov["python_version"]


def test_collect_provenance_defaults():
    prov = collect_provenance(
        model_id="m",
        model_version="v",
        checkpoint_hash=None,
        device="cpu",
        input_format="npy",
        modality=None,
        sampling_rate=None,
    )
    assert prov["preprocessing"] == {}
    assert prov["inference_params"] == {}
    assert prov["checkpoint_hash"] is None


def test_write_provenance(tmp_path):
    prov = collect_provenance(
        model_id="m",
        model_version="v",
        checkpoint_hash=None,
        device="cpu",
        input_format="npy",
        modality="eeg",
        sampling_rate=None,
    )
    out = tmp_path / "nested" / "provenance.json"
    write_provenance(prov, out)
    assert json.loads(out.read_text())["model_id"] == "m"


def test_write_run_output_npz_and_meta(tmp_path):
    import numpy as np

    from obrian.core.provenance import write_run_output

    result = {
        "output": {"embeddings": np.arange(6, dtype="float32").reshape(2, 3), "shape": [2, 3]},
        "provenance": {"model_id": "m", "device": "cpu"},
    }
    npz = tmp_path / "out" / "run.npz"
    meta = tmp_path / "out" / "run.json"
    write_run_output(result, npz, meta)
    assert np.load(npz)["embeddings"].shape == (2, 3)
    assert json.loads(meta.read_text())["model_id"] == "m"


def test_write_run_output_no_arrays_raises(tmp_path):
    import pytest

    from obrian.core.exceptions import ValidationError
    from obrian.core.provenance import write_run_output

    with pytest.raises(ValidationError, match="no array output"):
        write_run_output({"output": {"shape": [1]}, "provenance": {}}, tmp_path / "x.npz")


def test_write_run_output_meta_without_provenance(tmp_path):
    import numpy as np
    import pytest

    from obrian.core.exceptions import ValidationError
    from obrian.core.provenance import write_run_output

    result = {"output": {"embeddings": np.zeros((1, 2))}}
    with pytest.raises(ValidationError, match="no provenance"):
        write_run_output(result, tmp_path / "x.npz", tmp_path / "x.json")
    # meta_path=None still writes the npz
    out = write_run_output(result, tmp_path / "y.npz")
    assert (tmp_path / "y.npz").is_file() or out is None
