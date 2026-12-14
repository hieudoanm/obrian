import pytest
from fastapi.testclient import TestClient

from obrian.api.app import create_app
from obrian.core.runtime import BrainRuntime


@pytest.fixture()
def client(config, tmp_path):
    return TestClient(create_app(BrainRuntime(config), allowed_input_dirs=[tmp_path]))


def test_health_and_version(client):
    assert client.get("/api/health").json()["status"] == "ok"
    assert "version" in client.get("/api/version").json()


def test_list_models_includes_universal_brain(client):
    models = client.get("/api/models").json()
    ids = [m["id"] for m in models]
    assert "universal-brain-base" in ids
    ub = next(m for m in models if m["id"] == "universal-brain-base")
    assert ub["license"]["weights"] == "CC-BY-NC-4.0"
    assert ub["installed"] is False  # fresh tmp config


def test_get_unknown_model_404(client):
    assert client.get("/api/models/nope").status_code == 404


def test_encode_requires_path(client):
    resp = client.post(
        "/api/encode", json={"model": "universal-brain-base", "input": {}, "modality": "eeg"}
    )
    assert resp.status_code == 422


def test_encode_missing_model_400(client, tmp_path):
    f = tmp_path / "r.npy"
    import numpy as np

    np.save(f, np.zeros((2, 100), dtype="float32"))
    resp = client.post(
        "/api/encode",
        json={"model": "universal-brain-base", "input": {"path": str(f)}, "modality": "eeg"},
    )
    assert resp.status_code == 400


class _FakeHandle:
    class _Device:
        resolved = "cpu"

    device = _Device()

    def encode(self, recording, **kwargs):
        return {
            "model": "fake",
            "task": "encode",
            "output": {"shape": [1, 4], "dtype": "float32"},
            "metadata": {"device": "cpu"},
            "provenance": {"model_id": "fake"},
        }


class _FakeRuntime:
    def __init__(self):
        import types

        self.manager = types.SimpleNamespace(is_installed=lambda mid: True)

    def loaded_ids(self):
        return []

    def list_models(self):
        return []

    def get_model(self, model_id):
        from obrian.core.exceptions import ModelNotFoundError

        raise ModelNotFoundError(model_id)

    def load(self, model_id, device="auto"):
        return _FakeHandle()

    def unload(self, model_id):
        pass


def test_load_unload_encode_with_fake_runtime(config, tmp_path):
    client = TestClient(create_app(_FakeRuntime(), allowed_input_dirs=[tmp_path]))

    resp = client.post("/api/models/fake/load", params={"device": "cpu"})
    assert resp.status_code == 200
    assert resp.json()["device"] == "cpu"

    resp = client.post("/api/models/fake/unload")
    assert resp.status_code == 200
    assert resp.json()["status"] == "unloaded"

    f = tmp_path / "r.npy"
    import numpy as np

    np.save(f, np.zeros((2, 100), dtype="float32"))
    resp = client.post(
        "/api/encode",
        json={
            "model": "fake",
            "input": {"path": str(f)},
            "modality": "eeg",
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "completed"
    assert body["output"]["shape"] == [1, 4]
    assert body["output"]["dtype"] == "float32"
    assert body["request_id"]


# -- security ---------------------------------------------------------------


def _fake_client(config, tmp_path, **kwargs):
    return TestClient(create_app(_FakeRuntime(), **kwargs))


def test_encode_rejects_path_outside_allowed_dirs(config, tmp_path):
    allowed = tmp_path / "allowed"
    allowed.mkdir()
    outside = tmp_path / "secret.npy"
    import numpy as np

    np.save(outside, np.zeros((2, 100), dtype="float32"))
    client = _fake_client(config, tmp_path, allowed_input_dirs=[allowed])
    resp = client.post(
        "/api/encode",
        json={"model": "fake", "input": {"path": str(outside)}, "modality": "eeg"},
    )
    assert resp.status_code == 403


def test_encode_rejects_traversal(config, tmp_path):
    allowed = tmp_path / "allowed"
    allowed.mkdir()
    (allowed / "ok.npy").write_bytes(b"")
    client = _fake_client(config, tmp_path, allowed_input_dirs=[allowed])
    resp = client.post(
        "/api/encode",
        json={
            "model": "fake",
            "input": {"path": str(allowed / ".." / ".." / "etc" / "passwd")},
            "modality": "eeg",
        },
    )
    assert resp.status_code in (403, 422)


def test_encode_rejects_symlink_escape(config, tmp_path):
    allowed = tmp_path / "allowed"
    allowed.mkdir()
    outside = tmp_path / "outside.npy"
    import numpy as np

    np.save(outside, np.zeros((2, 100), dtype="float32"))
    link = allowed / "link.npy"
    link.symlink_to(outside)
    client = _fake_client(config, tmp_path, allowed_input_dirs=[allowed])
    resp = client.post(
        "/api/encode",
        json={"model": "fake", "input": {"path": str(link)}, "modality": "eeg"},
    )
    assert resp.status_code == 403


def test_api_key_required_when_configured(config, tmp_path):
    client = _fake_client(config, tmp_path, api_key="s3cret")
    assert client.get("/api/health").status_code == 200  # exempt
    assert client.get("/api/models").status_code == 401
    assert client.get("/api/models", headers={"Authorization": "Bearer s3cret"}).status_code == 200
    assert client.get("/api/models", headers={"X-API-Key": "wrong"}).status_code == 401


def test_oversized_body_rejected(config, tmp_path):
    client = _fake_client(config, tmp_path)
    big = "x" * (11 * 1024 * 1024)
    resp = client.post(
        "/api/encode",
        content=big,
        headers={"Content-Type": "application/json"},
    )
    assert resp.status_code == 413


def test_default_allowlist_confines_to_cwd(config, tmp_path, monkeypatch):
    """create_app() with no allowlist must not read arbitrary paths."""
    monkeypatch.chdir(tmp_path)
    import numpy as np

    np.save(tmp_path / "ok.npy", np.zeros((2, 10), dtype="float32"))
    outside = tmp_path.parent / "outside.npy"
    np.save(outside, np.zeros((2, 10), dtype="float32"))
    client = TestClient(create_app(_FakeRuntime()))
    resp = client.post(
        "/api/encode",
        json={"model": "fake", "input": {"path": str(outside)}, "modality": "eeg"},
    )
    assert resp.status_code == 403
    resp = client.post(
        "/api/encode",
        json={"model": "fake", "input": {"path": str(tmp_path / "ok.npy")}, "modality": "eeg"},
    )
    assert resp.status_code == 200  # inside cwd: passes the path check


def test_directory_path_rejected(config, tmp_path):
    client = _fake_client(config, tmp_path, allowed_input_dirs=[tmp_path])
    resp = client.post(
        "/api/encode",
        json={"model": "fake", "input": {"path": str(tmp_path)}, "modality": "eeg"},
    )
    assert resp.status_code == 422


def test_chunked_oversized_body_rejected(config, tmp_path):
    """No Content-Length header: limit applies to actual received bytes."""
    client = _fake_client(config, tmp_path)

    def chunks():
        for _ in range(12):
            yield b"x" * (1024 * 1024)

    resp = client.post(
        "/api/encode",
        content=chunks(),
        headers={"Content-Type": "application/json"},
    )
    assert resp.status_code == 413


def test_body_exactly_at_limit_passes_limiter(config, tmp_path):
    """Exactly _MAX_BODY_BYTES must not be rejected by the limiter itself
    (it fails later as invalid JSON -> 422, proving the bytes were read)."""
    from obrian.api.app import _MAX_BODY_BYTES

    client = _fake_client(config, tmp_path)
    resp = client.post(
        "/api/encode",
        content=b"x" * _MAX_BODY_BYTES,
        headers={"Content-Type": "application/json"},
    )
    assert resp.status_code == 422


def test_oversized_by_one_byte_rejected(config, tmp_path):
    from obrian.api.app import _MAX_BODY_BYTES

    client = _fake_client(config, tmp_path)
    resp = client.post(
        "/api/encode",
        content=b"x" * (_MAX_BODY_BYTES + 1),
        headers={"Content-Type": "application/json"},
    )
    assert resp.status_code == 413


def test_understated_content_length_still_limited(config, tmp_path):
    """A wrong (too-small) Content-Length must not bypass the byte counter."""
    client = _fake_client(config, tmp_path)

    def chunks():
        for _ in range(12):
            yield b"x" * (1024 * 1024)

    resp = client.post(
        "/api/encode",
        content=chunks(),
        headers={"Content-Type": "application/json", "Content-Length": "10"},
    )
    assert resp.status_code == 413


def test_encode_leaves_model_resident(config, tmp_path):
    """encode auto-loads and keeps the model loaded for reuse; unload frees it."""
    runtime = _FakeRuntime()
    loaded = set()
    runtime.loaded_ids = lambda: sorted(loaded)
    orig_load = runtime.load

    def tracking_load(model_id, device="auto"):
        loaded.add(model_id)
        return orig_load(model_id, device=device)

    runtime.load = tracking_load
    runtime.unload = lambda model_id: loaded.discard(model_id)
    client = TestClient(create_app(runtime, allowed_input_dirs=[tmp_path]))

    import numpy as np

    f = tmp_path / "r.npy"
    np.save(f, np.zeros((2, 100), dtype="float32"))
    body = {"model": "fake", "input": {"path": str(f)}, "modality": "eeg"}
    assert client.post("/api/encode", json=body).status_code == 200
    assert client.get("/api/health").json()["loaded"] == ["fake"]
    assert client.post("/api/encode", json=body).status_code == 200
    assert client.post("/api/models/fake/unload").status_code == 200
    assert client.get("/api/health").json()["loaded"] == []
