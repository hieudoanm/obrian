from pathlib import Path

import pytest
import yaml

from obrian.core.exceptions import ModelNotFoundError
from obrian.core.registry import Registry
from obrian.models.manifest import ModelManifest


def test_bundled_manifest_loads():
    reg = Registry()
    m = reg.get("universal-brain-base")
    assert m.id == "universal-brain-base"
    assert "eeg" in m.modalities
    assert m.license.weights == "CC-BY-NC-4.0"


def test_unknown_model_raises():
    with pytest.raises(ModelNotFoundError):
        Registry().get("does-not-exist")


def test_search_filters():
    reg = Registry()
    assert [m.id for m in reg.search("universal")] == [
        # braindit: description "universal multi-state fMRI foundation model"
        "braindit",
        # spotr: description "universal SSL for physiological signals"
        "spotr",
        "universal-brain-base",
        "universal-brain-small",
        "universal-brain-tiny",
        "universal-brain-xtiny",
    ]
    assert reg.search("fmri")  # universal-brain-base supports fmri
    assert reg.search("nonexistent-modality") == []


def test_manifest_roundtrip(tmp_path: Path):
    m = ModelManifest(
        id="fake",
        name="Fake",
        modalities=["eeg"],
        capabilities=["encode"],
        adapter={"module": "x", "class": "Y"},
    )
    p = tmp_path / "fake.yaml"
    p.write_text(m.to_yaml())
    assert ModelManifest.from_yaml(p).id == "fake"


def test_extra_registry_dir(tmp_path: Path):
    d = tmp_path / "extra"
    d.mkdir()
    (d / "extra.yaml").write_text(
        yaml.safe_dump(
            {
                "id": "extra-model",
                "name": "Extra",
                "modalities": ["meg"],
                "capabilities": ["encode"],
                "adapter": {"module": "x", "class": "Y"},
            }
        )
    )
    reg = Registry(extra_dirs=[d])
    assert reg.get("extra-model").modalities == ["meg"]
