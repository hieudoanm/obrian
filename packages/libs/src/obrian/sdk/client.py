"""Python SDK client for a running OBrian server.

``BrainClient`` (sync) and ``AsyncBrainClient`` (async) share the same
endpoint definitions; only the transport differs. Every response is
status-checked and failures raise typed ``Remote*`` errors.
"""

from __future__ import annotations

import logging
import uuid
from typing import Any

import httpx

from obrian.core.config import Config
from obrian.core.exceptions import RemoteAPIError, RemoteConnectionError

logger = logging.getLogger(__name__)


def _request_id() -> str:
    return uuid.uuid4().hex[:12]


def _check(resp: httpx.Response) -> httpx.Response:
    """Raise typed errors for transport and HTTP failures."""
    try:
        resp.raise_for_status()
    except httpx.HTTPStatusError as e:
        request_id = resp.headers.get("x-request-id")
        detail = ""
        try:
            body = resp.json()
            detail = body.get("error") or body.get("detail") or ""
            request_id = request_id or body.get("request_id")
        except Exception:
            pass
        message = f"OBrian API error {resp.status_code}: {detail or resp.reason_phrase}"
        if request_id:
            message += f" (request_id={request_id})"
        raise RemoteAPIError(message, status_code=resp.status_code, request_id=request_id) from e
    return resp


def _connect_error(e: httpx.HTTPError) -> RemoteConnectionError:
    return RemoteConnectionError(f"Cannot reach OBrian server: {e}")


def _parse(resp: httpx.Response) -> Any:
    """Decode a checked response; malformed bodies are typed API errors."""
    try:
        return resp.json()
    except ValueError as e:
        raise RemoteAPIError(
            f"OBrian server returned invalid JSON (HTTP {resp.status_code})",
            status_code=resp.status_code,
            request_id=resp.headers.get("x-request-id"),
        ) from e


class _Endpoints:
    """Shared endpoint definitions — the only place API paths live."""

    @staticmethod
    def version() -> tuple[str, str, dict[str, Any]]:
        return "GET", "/api/version", {}

    @staticmethod
    def health() -> tuple[str, str, dict[str, Any]]:
        return "GET", "/api/health", {}

    @staticmethod
    def list_models() -> tuple[str, str, dict[str, Any]]:
        return "GET", "/api/models", {}

    @staticmethod
    def get_model(model_id: str) -> tuple[str, str, dict[str, Any]]:
        return "GET", f"/api/models/{model_id}", {}

    @staticmethod
    def load(model_id: str, device: str) -> tuple[str, str, dict[str, Any]]:
        return "POST", f"/api/models/{model_id}/load", {"params": {"device": device}}

    @staticmethod
    def unload(model_id: str) -> tuple[str, str, dict[str, Any]]:
        return "POST", f"/api/models/{model_id}/unload", {}

    @staticmethod
    def encode(
        model: str, path: str, modality: str | None, params: dict[str, Any]
    ) -> tuple[str, str, dict[str, Any]]:
        body = {"model": model, "input": {"path": path}, "modality": modality, "params": params}
        return "POST", "/api/encode", {"json": body}


class BrainClient:
    """Synchronous httpx wrapper over the OBrian REST API."""

    def __init__(
        self,
        base_url: str | None = None,
        timeout: float | None = None,
        *,
        api_key: str | None = None,
    ) -> None:
        cfg = Config()
        headers = {"X-Request-ID": _request_id()}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        self._client = httpx.Client(
            base_url=base_url or cfg.api_url,
            timeout=timeout if timeout is not None else cfg.request_timeout,
            headers=headers,
        )

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> BrainClient:
        return self

    def __exit__(self, *_) -> None:
        self.close()

    def _call(self, endpoint: tuple[str, str, dict[str, Any]]) -> dict[str, Any]:
        method, path, kwargs = endpoint
        try:
            resp = self._client.request(method, path, **kwargs)
        except httpx.HTTPError as e:
            raise _connect_error(e) from e
        logger.debug("%s %s -> %s", method, path, resp.status_code)
        return _parse(_check(resp))

    # -- API -----------------------------------------------------------------

    def version(self) -> dict[str, str]:
        return self._call(_Endpoints.version())

    def health(self) -> dict[str, Any]:
        """``{"status", "loaded"}`` — which models the server holds."""
        return self._call(_Endpoints.health())

    def list_models(self) -> list[dict[str, Any]]:
        return self._call(_Endpoints.list_models())

    def get_model(self, model_id: str) -> dict[str, Any]:
        return self._call(_Endpoints.get_model(model_id))

    def load(self, model_id: str, device: str = "auto") -> dict[str, Any]:
        return self._call(_Endpoints.load(model_id, device))

    def unload(self, model_id: str) -> dict[str, Any]:
        return self._call(_Endpoints.unload(model_id))

    def encode(
        self,
        model: str,
        path: str,
        modality: str | None = None,
        **params: Any,
    ) -> dict[str, Any]:
        """Run encode on a server-local recording path.

        ``path`` must be accessible to the *server* (it is not uploaded).
        Returns metadata + output shape/dtype; raw tensors stay server-side —
        use the in-process SDK for tensor outputs.
        """
        return self._call(_Endpoints.encode(model, path, modality, params))


class AsyncBrainClient:
    """Async counterpart of ``BrainClient`` over ``httpx.AsyncClient``."""

    def __init__(
        self,
        base_url: str | None = None,
        timeout: float | None = None,
        *,
        api_key: str | None = None,
    ) -> None:
        cfg = Config()
        headers = {"X-Request-ID": _request_id()}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        self._client = httpx.AsyncClient(
            base_url=base_url or cfg.api_url,
            timeout=timeout if timeout is not None else cfg.request_timeout,
            headers=headers,
        )

    async def close(self) -> None:
        await self._client.aclose()

    async def __aenter__(self) -> AsyncBrainClient:
        return self

    async def __aexit__(self, *_) -> None:
        await self.close()

    async def _call(self, endpoint: tuple[str, str, dict[str, Any]]) -> dict[str, Any]:
        method, path, kwargs = endpoint
        try:
            resp = await self._client.request(method, path, **kwargs)
        except httpx.HTTPError as e:
            raise _connect_error(e) from e
        logger.debug("%s %s -> %s", method, path, resp.status_code)
        return _parse(_check(resp))

    async def version(self) -> dict[str, str]:
        return await self._call(_Endpoints.version())

    async def health(self) -> dict[str, Any]:
        return await self._call(_Endpoints.health())

    async def list_models(self) -> list[dict[str, Any]]:
        return await self._call(_Endpoints.list_models())

    async def get_model(self, model_id: str) -> dict[str, Any]:
        return await self._call(_Endpoints.get_model(model_id))

    async def load(self, model_id: str, device: str = "auto") -> dict[str, Any]:
        return await self._call(_Endpoints.load(model_id, device))

    async def unload(self, model_id: str) -> dict[str, Any]:
        return await self._call(_Endpoints.unload(model_id))

    async def encode(
        self,
        model: str,
        path: str,
        modality: str | None = None,
        **params: Any,
    ) -> dict[str, Any]:
        return await self._call(_Endpoints.encode(model, path, modality, params))
