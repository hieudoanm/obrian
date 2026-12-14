import json
import sys
from pathlib import Path

import pytest

from obrian.core.downloader import download_artifact, download_model
from obrian.core.exceptions import DownloadError, ModelDependencyError
from obrian.models.manifest import Artifact, ModelManifest


def test_non_huggingface_source_rejected(tmp_path):
    artifact = Artifact(name="ckpt", source="local", repository=None)
    with pytest.raises(DownloadError, match="unsupported source"):
        download_artifact(artifact, tmp_path / "out")


def test_huggingface_without_repository_rejected(tmp_path):
    artifact = Artifact(name="ckpt", source="huggingface", repository=None)
    with pytest.raises(DownloadError, match="unsupported source"):
        download_artifact(artifact, tmp_path / "out")


def test_download_artifact_writes_snapshot_and_meta(tmp_path, monkeypatch):
    import huggingface_hub

    def fake_snapshot(repo_id, revision, local_dir, allow_patterns=None):
        d = Path(local_dir)
        (d / "weights.bin").write_bytes(b"weights")
        (d / "config.json").write_text("{}")
        return str(d)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_snapshot)
    artifact = Artifact(
        name="ckpt",
        repository="org/repo",
        revision="main",
        filename="weights.bin",
    )
    out = download_artifact(artifact, tmp_path / "ckpt")
    assert (out / "weights.bin").is_file()
    meta = json.loads((tmp_path / "ckpt" / "ckpt.artifact.json").read_text())
    assert meta["repository"] == "org/repo"
    names = {f["name"] for f in meta["files"]}
    assert "weights.bin" in names
    assert all(f["size_bytes"] > 0 for f in meta["files"])


def test_download_model_downloads_each_artifact(tmp_path, monkeypatch):
    import huggingface_hub

    def fake_snapshot(**kw):
        d = Path(kw["local_dir"])
        (d / "w.bin").write_bytes(b"w")
        return str(d)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_snapshot)
    manifest = ModelManifest(
        id="m",
        name="M",
        modalities=["eeg"],
        artifacts=[
            Artifact(name="a", repository="org/a"),
            Artifact(name="b", repository="org/b"),
        ],
    )
    paths = download_model(manifest, tmp_path / "model")
    assert len(paths) == 2
    assert (tmp_path / "model" / "checkpoints" / "a" / "a.artifact.json").is_file()


def test_missing_hf_extra_raises(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "huggingface_hub", None)
    artifact = Artifact(name="ckpt", repository="org/repo")
    with pytest.raises(ModelDependencyError, match="hf"):
        download_artifact(artifact, tmp_path / "out")


def test_snapshot_failure_wrapped(tmp_path, monkeypatch):
    import huggingface_hub

    def boom(**kw):
        raise RuntimeError("network down")

    monkeypatch.setattr(huggingface_hub, "snapshot_download", boom)
    artifact = Artifact(name="ckpt", repository="org/repo")
    with pytest.raises(DownloadError, match="network down"):
        download_artifact(artifact, tmp_path / "out")
