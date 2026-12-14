"""FastAPI application for OBrian."""

from __future__ import annotations

import hmac
import time
import uuid
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field
from starlette.responses import JSONResponse

from obrian import __version__
from obrian.core.exceptions import OpenBrainError
from obrian.core.runtime import BrainRuntime
from obrian.data.formats import load_recording
from obrian.models.manifest import ModelManifest

_MAX_BODY_BYTES = 10 * 1024 * 1024  # encode requests carry paths, not data
_AUTH_EXEMPT = {"/api/health"}


class EncodeRequest(BaseModel):
    model: str
    input: dict[str, Any] = Field(description="{path, format?} — recording file")
    modality: str | None = None
    task: Literal["encode"] = "encode"
    device: str = "auto"
    params: dict[str, Any] = Field(default_factory=dict)


def _tensor_meta(output: dict[str, Any]) -> dict[str, Any]:
    """Describe tensor output without serialising raw values."""
    tokens = output.get("tokens")
    shape = output.get("shape")
    dtype = output.get("dtype")
    if shape is None and tokens is not None:
        shape = list(tokens.shape)
        dtype = str(tokens.dtype)
    return {"shape": shape, "dtype": dtype}


def _resolve_input_path(path_str: str, allowed_dirs: list[Path] | None) -> Path:
    """Resolve symlinks/.. and enforce the input-directory allowlist."""
    path = Path(path_str).expanduser().resolve()
    if allowed_dirs is not None:
        roots = [d.resolve() for d in allowed_dirs]
        if not any(path.is_relative_to(root) for root in roots):
            raise HTTPException(
                403,
                f"Input path is outside the allowed directories: {path}",
            )
    if not path.is_file():
        raise HTTPException(422, f"Input file does not exist: {path}")
    return path


def create_app(
    runtime: BrainRuntime | None = None,
    *,
    allowed_input_dirs: list[Path] | None = None,
    api_key: str | None = None,
) -> FastAPI:
    runtime = runtime or BrainRuntime()
    if allowed_input_dirs is None:
        # Safe default: recordings are confined to the working directory.
        allowed_input_dirs = [Path.cwd()]
    app = FastAPI(title="OBrian", version=__version__, max_body_size=_MAX_BODY_BYTES)
    app.state.runtime = runtime

    @app.middleware("http")
    async def _guard(request: Request, call_next):
        if request.url.path.startswith("/api/") and request.url.path not in _AUTH_EXEMPT:
            if api_key is not None:
                token = request.headers.get("authorization", "").removeprefix(
                    "Bearer "
                ) or request.headers.get("x-api-key", "")
                # compare_digest: constant-time, no key material in logs
                if not token or not hmac.compare_digest(token, api_key):
                    return JSONResponse({"error": "unauthorized"}, status_code=401)
        return await call_next(request)

    @app.exception_handler(OpenBrainError)
    async def _open_brain_error(_: Request, exc: OpenBrainError):
        from fastapi.responses import JSONResponse

        return JSONResponse(status_code=400, content={"error": str(exc)})

    @app.get("/api/version")
    def version() -> dict[str, str]:
        return {"version": __version__}

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        return {"status": "ok", "loaded": runtime.loaded_ids()}

    @app.get("/api/models")
    def list_models() -> list[dict[str, Any]]:
        return [_model_json(m, runtime) for m in runtime.list_models()]

    @app.get("/api/models/{model_id}")
    def get_model(model_id: str) -> dict[str, Any]:
        try:
            return _model_json(runtime.get_model(model_id), runtime)
        except OpenBrainError as e:
            raise HTTPException(404, str(e)) from e

    @app.post("/api/models/{model_id}/load")
    def load_model(model_id: str, device: str = "auto") -> dict[str, Any]:
        try:
            handle = runtime.load(model_id, device=device)
        except OpenBrainError as e:
            raise HTTPException(400, str(e)) from e
        return {"model": model_id, "device": handle.device.resolved}

    @app.post("/api/models/{model_id}/unload")
    def unload_model(model_id: str) -> dict[str, str]:
        try:
            runtime.unload(model_id)
        except OpenBrainError as e:
            raise HTTPException(400, str(e)) from e
        return {"model": model_id, "status": "unloaded"}

    @app.post("/api/encode")
    def encode(req: EncodeRequest) -> dict[str, Any]:
        request_id = uuid.uuid4().hex[:12]
        started = time.perf_counter()
        try:
            path = req.input.get("path")
            if not path:
                raise HTTPException(422, "input.path is required")
            recording = load_recording(
                _resolve_input_path(str(path), allowed_input_dirs),
                modality=req.modality,
            )
            handle = runtime.load(req.model, device=req.device)
            result = handle.encode(recording, modality=req.modality, **req.params)
        except HTTPException:
            raise
        except OpenBrainError as e:
            raise HTTPException(400, str(e)) from e
        return {
            "request_id": request_id,
            "model": result["model"],
            "task": result["task"],
            "status": "completed",
            "output": _tensor_meta(result["output"]),
            "metadata": result["metadata"],
            "provenance": result.get("provenance"),
            "duration_seconds": round(time.perf_counter() - started, 4),
        }

    return app


def _model_json(m: ModelManifest, runtime: BrainRuntime) -> dict[str, Any]:
    return {
        "id": m.id,
        "name": m.name,
        "version": m.version,
        "modalities": m.modalities,
        "capabilities": m.capabilities,
        "license": m.license.model_dump(),
        "status": m.status,
        "installed": runtime.manager.is_installed(m.id),
    }
