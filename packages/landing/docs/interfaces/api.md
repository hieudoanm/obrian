`obrian serve` exposes the runtime over HTTP on `127.0.0.1:11435` (localhost only — there is no auth). The interactive docs are at `/docs` on the server itself.

## Starting the server

```bash
uv tool install 'obrian[serve,sdk] @ https://github.com/hieudoanm/obrian/releases/download/latest/obrian.tar.gz'
obrian serve                      # http://127.0.0.1:11435
obrian serve --port 8080          # custom port
```

## Endpoints

| Method & path | Description |
| --- | --- |
| `GET /api/version` | Runtime version → `{version}` |
| `GET /api/health` | Liveness + loaded models → `{status, loaded[]}` |
| `GET /api/models` | All registry manifests + `installed` flag |
| `GET /api/models/{id}` | One manifest; 404 if unknown |
| `POST /api/models/{id}/load?device=auto` | Load a model → `{model, device}` |
| `POST /api/models/{id}/unload` | Unload → `{model, status}` |
| `POST /api/encode` | Run inference (see below) |

Model summary objects contain `id, name, version, modalities, capabilities, license, status, installed`.

## POST /api/encode

Request body (`EncodeRequest`):

```json
{
  "model": "biot-six-datasets", // required
  "input": { "path": "rec.fif" }, // required; "format" optional
  "modality": "eeg", // optional override
  "task": "encode", // only "encode" in v0.1
  "device": "auto", // cpu | mps | cuda | auto
  "params": { "channels": ["Fp1"] } // adapter kwargs
}
```

Response:

```json
{
  "request_id": "a1b2c3d4e5f6",
  "model": "biot-six-datasets",
  "task": "encode",
  "status": "completed",
  "output": { "shape": [1, 8, 160], "dtype": "float32" },
  "metadata": { "modality": "eeg", "device": "cpu", "duration_seconds": 0.42 },
  "provenance": {/* see /docs/provenance */},
  "duration_seconds": 0.43
}
```

Raw tensors never cross the wire — `output` is shape/dtype metadata only. For tensor access use the [Python SDK in-process](/docs/interfaces/sdk/).

```bash
curl -s localhost:11435/api/encode \
  -H 'content-type: application/json' \
  -d '{"model":"biot-six-datasets","input":{"path":"rec.fif"},
       "modality":"eeg","params":{"channels":["Fp1","Fp2"]}}'
```

## Errors

- `OpenBrainError` → **400** with `{error: "…"}`
- Unknown model id → **404**
- Missing `input.path` or invalid body → **422**

Load state is shared with the CLI — `obrian ps` and `/api/health` read the same `runtime-state.json`.
