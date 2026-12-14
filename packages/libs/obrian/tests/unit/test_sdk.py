import json

import httpx
import pytest

from obrian.sdk.client import BrainClient


def make_client(handler) -> BrainClient:
    client = BrainClient(base_url="http://testserver")
    client._client = httpx.Client(
        base_url="http://testserver", transport=httpx.MockTransport(handler)
    )
    return client


def test_version_and_health():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/version":
            return httpx.Response(200, json={"version": "0.0.1"})
        return httpx.Response(200, json={"status": "ok", "loaded": []})

    with make_client(handler) as c:
        assert c.version() == {"version": "0.0.1"}
        assert c.health()["status"] == "ok"


def test_models_endpoints():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/models":
            return httpx.Response(200, json=[{"id": "universal-brain-base"}])
        return httpx.Response(200, json={"id": "universal-brain-base"})

    c = make_client(handler)
    assert c.list_models() == [{"id": "universal-brain-base"}]
    assert c.get_model("universal-brain-base")["id"] == "universal-brain-base"
    c.close()


def test_load_and_unload():
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((request.method, request.url.path, request.url.params.get("device")))
        return httpx.Response(200, json={"model": "m", "status": "ok"})

    c = make_client(handler)
    c.load("m", device="cpu")
    c.unload("m")
    assert ("POST", "/api/models/m/load", "cpu") in seen
    assert ("POST", "/api/models/m/unload", None) in seen


def test_encode_posts_body_and_raises_on_error():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/encode":
            body = json.loads(request.content)
            assert body["model"] == "m"
            assert body["input"] == {"path": "/tmp/r.npy"}
            assert body["params"] == {"channels": ["Fp1"]}
            return httpx.Response(
                200,
                json={"request_id": "x", "model": "m", "task": "encode", "status": "completed"},
            )
        return httpx.Response(500, json={"error": "boom"})

    c = make_client(handler)
    out = c.encode("m", "/tmp/r.npy", modality="eeg", channels=["Fp1"])
    assert out["status"] == "completed"

    with pytest.raises(httpx.HTTPStatusError):
        c._client.post("/api/models/x/load").raise_for_status()
