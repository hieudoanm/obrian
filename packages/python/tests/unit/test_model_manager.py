import json
import os

import pytest

from obrian.core.exceptions import (
    AlreadyInstalledError,
    IntegrityError,
    ModelNotFoundError,
    ModelNotInstalledError,
)
from obrian.core.model_manager import ModelManager
from obrian.core.registry import Registry


def _fake_download(manifest, model_dir):
    d = model_dir / "checkpoints" / "checkpoint"
    d.mkdir(parents=True, exist_ok=True)
    (d / "weights.bin").write_bytes(b"x" * 10)
    return [d]


@pytest.fixture()
def mgr(config):
    config.ensure_dirs()
    return ModelManager(config, Registry())


def test_pull_writes_manifest_and_metadata(mgr, monkeypatch):
    calls = []

    def fake_download(manifest, model_dir):
        calls.append(manifest.id)
        d = model_dir / "checkpoints" / "checkpoint"
        d.mkdir(parents=True, exist_ok=True)
        (d / "weights.bin").write_bytes(b"x" * 10)
        return [d]

    monkeypatch.setattr("obrian.core.model_manager.download_model", fake_download)
    installed = mgr.pull("universal-brain-base")
    assert calls == ["universal-brain-base"]
    assert installed.installed
    assert (installed.path / "manifest.yaml").is_file()
    assert json.loads((installed.path / "metadata.json").read_text())["id"] == (
        "universal-brain-base"
    )
    assert mgr.is_installed("universal-brain-base")


def test_pull_twice_rejected(mgr, monkeypatch):
    monkeypatch.setattr(
        "obrian.core.model_manager.download_model",
        _fake_download,
    )
    mgr.pull("universal-brain-base")
    with pytest.raises(AlreadyInstalledError):
        mgr.pull("universal-brain-base")


def test_remove(mgr, monkeypatch):
    monkeypatch.setattr("obrian.core.model_manager.download_model", _fake_download)
    mgr.pull("universal-brain-base")
    mgr.remove("universal-brain-base")
    assert not mgr.is_installed("universal-brain-base")
    with pytest.raises(ModelNotFoundError):
        mgr.remove("universal-brain-base")


def test_remove_unknown_id(mgr):
    with pytest.raises(ModelNotFoundError):
        mgr.remove("nope")


def test_get_manifest_installed_only(mgr):
    with pytest.raises(ModelNotInstalledError):
        mgr.get_manifest("universal-brain-base", installed_only=True)


def test_loaded_state_roundtrip(mgr):
    assert mgr.loaded_models() == []
    mgr.mark_loaded("universal-brain-base", "cpu")
    loaded = mgr.loaded_models()
    assert loaded[0]["model"] == "universal-brain-base"
    assert loaded[0]["device"] == "cpu"
    assert loaded[0]["pid"] == os.getpid()
    mgr.mark_loaded("universal-brain-base", "mps")  # replaces, no dup
    assert len(mgr.loaded_models()) == 1
    mgr.mark_unloaded("universal-brain-base")
    assert mgr.loaded_models() == []


def test_list_installed(mgr, monkeypatch):
    assert mgr.list_installed() == []
    monkeypatch.setattr(
        "obrian.core.model_manager.download_model",
        _fake_download,
    )
    mgr.pull("universal-brain-base")
    installed = mgr.list_installed()
    assert [m.manifest.id for m in installed] == ["universal-brain-base"]
    assert installed[0].size_bytes > 0


def test_pull_records_checkpoint_hashes(mgr, monkeypatch):
    def fake_download(manifest, model_dir):
        d = model_dir / "checkpoints" / "checkpoint"
        d.mkdir(parents=True, exist_ok=True)
        (d / "weights.safetensors").write_bytes(b"w" * 100)
        return [d]

    monkeypatch.setattr("obrian.core.model_manager.download_model", fake_download)
    mgr.pull("universal-brain-base")
    meta = json.loads((mgr.model_dir("universal-brain-base") / "metadata.json").read_text())
    assert "checkpoint/weights.safetensors" in meta["checkpoint_sha256"]
    assert len(meta["checkpoint_sha256"]["checkpoint/weights.safetensors"]) == 64


def test_pull_empty_existing_dir_allowed(mgr, monkeypatch):
    mgr.model_dir("universal-brain-base").mkdir(parents=True)
    monkeypatch.setattr(
        "obrian.core.model_manager.download_model",
        _fake_download,
    )
    installed = mgr.pull("universal-brain-base")
    assert installed.installed


def _fake_download_slow(manifest, model_dir, delay=0.2):
    import time as _t

    _t.sleep(delay)
    d = model_dir / "checkpoints" / "checkpoint"
    d.mkdir(parents=True, exist_ok=True)
    (d / "weights.bin").write_bytes(b"x" * 10)
    return [d]


def test_concurrent_pulls_serialised(mgr, monkeypatch):
    """Two threads pulling the same model: one wins, the other is rejected."""
    import threading

    monkeypatch.setattr(
        "obrian.core.model_manager.download_model",
        lambda m, d: _fake_download_slow(m, d),
    )
    results = []

    def pull():
        try:
            mgr.pull("universal-brain-base")
            results.append("ok")
        except AlreadyInstalledError:
            results.append("already")
        except Exception as e:  # noqa: BLE001 - record for assertion
            results.append(type(e).__name__)

    threads = [threading.Thread(target=pull) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert sorted(results) == ["already", "ok"]
    assert mgr.is_installed("universal-brain-base")


def test_failed_pull_leaves_nothing_and_retries(mgr, monkeypatch):
    calls = []

    def flaky(manifest, model_dir):
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("network down")
        return _fake_download(manifest, model_dir)

    monkeypatch.setattr("obrian.core.model_manager.download_model", flaky)
    with pytest.raises(RuntimeError):
        mgr.pull("universal-brain-base")
    assert not mgr.is_installed("universal-brain-base")
    # no stray temp dirs or lock files
    leftovers = [p.name for p in mgr.config.models_dir.iterdir() if p.name.startswith(".")]
    assert leftovers == []
    installed = mgr.pull("universal-brain-base")
    assert installed.installed


def test_pull_rejects_empty_files(mgr, monkeypatch):
    def empty_dl(manifest, model_dir):
        d = model_dir / "checkpoints" / "checkpoint"
        d.mkdir(parents=True, exist_ok=True)
        (d / "weights.bin").write_bytes(b"")
        return [d]

    monkeypatch.setattr("obrian.core.model_manager.download_model", empty_dl)
    with pytest.raises(IntegrityError, match="empty or is missing"):
        mgr.pull("universal-brain-base")
    assert not mgr.is_installed("universal-brain-base")


def test_pull_rejects_missing_declared_filename(mgr, monkeypatch):
    """luna's manifest declares filename: LUNA_base.safetensors — a download
    without it must fail verification even though the dir is non-empty."""
    monkeypatch.setattr("obrian.core.model_manager.download_model", _fake_download)
    with pytest.raises(IntegrityError, match="LUNA_base.safetensors"):
        mgr.pull("luna")
    assert not mgr.is_installed("luna")


def test_state_is_per_process(mgr):
    """A second process's load record survives this process's unload."""
    import json as _json
    import subprocess
    import sys

    foreign = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        mgr.config.ensure_dirs()
        mgr.config.state_file.write_text(
            _json.dumps(
                {
                    "loaded": [
                        {"model": "universal-brain-base", "device": "cpu", "pid": foreign.pid},
                        {"model": "biot-six-datasets", "device": "mps", "pid": os.getpid()},
                    ]
                }
            )
        )
        mgr.mark_loaded("universal-brain-base", "cpu")
        mgr.mark_unloaded("universal-brain-base")
        loaded = mgr.loaded_models()
        # foreign process's record untouched; this process's removed
        assert any(m["model"] == "universal-brain-base" and m["pid"] == foreign.pid for m in loaded)
        assert not any(
            m["model"] == "universal-brain-base" and m["pid"] == os.getpid() for m in loaded
        )
        # unrelated own record also survives
        assert any(m["model"] == "biot-six-datasets" and m["pid"] == os.getpid() for m in loaded)
        # alive filter sees the foreign process too
        assert any(m["pid"] == foreign.pid for m in mgr.alive_loaded_models())
    finally:
        foreign.terminate()
        foreign.wait()


def test_dead_process_entries_hidden_and_pruned(mgr):
    dead_pid = 2**22 + 12345  # implausible pid
    mgr.config.ensure_dirs()
    import json as _json

    mgr.config.state_file.write_text(
        _json.dumps({"loaded": [{"model": "x", "device": "cpu", "pid": dead_pid}]})
    )
    assert mgr.alive_loaded_models() == []
    mgr.mark_loaded("universal-brain-base", "cpu")
    # write pruned the dead entry
    assert all(m["pid"] != dead_pid for m in mgr.loaded_models())


def test_pull_integrity_status_is_honest(mgr, monkeypatch):
    """Local SHA-256 fingerprints must be labelled as such, never 'verified'."""

    def fake_download(manifest, model_dir):
        d = model_dir / "checkpoints" / "checkpoint"
        d.mkdir(parents=True, exist_ok=True)
        (d / "w.safetensors").write_bytes(b"w" * 10)
        # no .artifact.json -> no revisions -> revision_pinned False
        return [d]

    monkeypatch.setattr("obrian.core.model_manager.download_model", fake_download)
    mgr.pull("universal-brain-base")
    meta = json.loads((mgr.model_dir("universal-brain-base") / "metadata.json").read_text())
    integrity = meta["integrity"]
    assert integrity["status"] == "local_fingerprint_recorded"
    assert integrity["algorithm"] == "sha256"
    assert integrity["revision_pinned"] is False
    assert "no upstream checksum" in integrity["scope"]


def test_integrity_revision_pinned_requires_commit_sha():
    from obrian.core.model_manager import _integrity_status

    sha = "a" * 40
    assert _integrity_status({"m": sha})["revision_pinned"] is True
    assert _integrity_status({"m": "main"})["revision_pinned"] is False
    assert _integrity_status({"m": "v1.0"})["revision_pinned"] is False
    assert _integrity_status({})["revision_pinned"] is False


def test_concurrent_state_writes_not_corrupted(mgr):
    """Parallel mark_loaded/mark_unloaded must not corrupt the JSON state."""
    import threading

    errors = []

    def worker(i):
        try:
            for j in range(10):
                mgr.mark_loaded(f"m{i}-{j}", "cpu")
                mgr.mark_unloaded(f"m{i}-{j}")
        except Exception as e:  # noqa: BLE001
            errors.append(e)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    # state file remains valid JSON with only live-pid entries
    loaded = mgr.loaded_models()
    assert all(m["pid"] == os.getpid() for m in loaded)
