# 06 — API specification

## CLI

`obrian [--help]` — typer app; global flags are per-command `--json` where noted. Exit codes: 0 ok, 1 runtime `OpenBrainError`, 2 usage.

| Command | Arguments / options |  |  |  |
| --- | --- | --- | --- | --- |
| `version` | — |  |  |  |
| `search` | `[query]`, `--json` |  |  |  |
| `pull` | `<model>` |  |  |  |
| `list` | `--json` |  |  |  |
| `show` | `<model>`, `--json` |  |  |  |
| `inspect` | `<model>`, `--json` (metadata-only), `--runtime` (loads weights then unloads), `--device` |  |  |  |
| `ps` | `--json` |  |  |  |
| `rm` | `<model>`, `-y/--yes` |  |  |  |
| `run` | `<model>`, `-i/--input PATH` (required), `-m/--modality`, `-t/--task encode`, `-d/--device cpu | mps | cuda[:N] | auto`, `-c/--channels a,b,c`, `-o/--output NPZ`, `--metadata JSON`, `--json` |
| `serve` | `--host` (default `127.0.0.1`), `--port` (default `11435`), `--allow-remote`, `--api-key`, `--allow-insecure-remote`, `--input-dir PATH` (repeatable) |  |  |  |

`--json` outputs are machine-readable dumps of the same objects the tables show (manifest `model_dump`, installed list, adapter `get_info()`, encode `{model, task, metadata{shape,dtype}}`).

## REST API — `obrian serve` (FastAPI, `create_app()`)

Base: `http://127.0.0.1:11435`. Errors: `OpenBrainError` → 400 `{"error": msg}`; unknown model → 404; invalid body → 422.

| Method & path | Body / params | Returns |
| --- | --- | --- |
| `GET /api/version` | — | `{version}` |
| `GET /api/health` | — | `{status, loaded[]}` |
| `GET /api/models` | — | manifest summaries + `installed` flag |
| `GET /api/models/{id}` | — | one manifest summary; 404 if unknown |
| `POST /api/models/{id}/load` | `?device=auto` | `{model, device}` |
| `POST /api/models/{id}/unload` | — | `{model, status}` |
| `POST /api/encode` | `{model, input:{path, format?}, modality?, task:"encode", device, params{}}` | `{request_id, model, task, status, output:{shape,dtype}, metadata, provenance, duration_seconds}` |

`input.path` is a server-local recording path; `params` forwards kwargs to the adapter (e.g. `channels`).

### Model lifecycle

- `POST /api/models/{id}/load` loads the adapter into the server process. Loading an already-loaded model is idempotent — the existing handle is returned and no duplicate adapter is created.
- `POST /api/models/{id}/unload` frees the adapter and removes only this process's entry from the shared loaded-state file; entries recorded by other processes are untouched.
- `POST /api/encode` loads the model on demand when needed and **leaves it resident** afterwards so subsequent encodes reuse the same adapter. There is no automatic idle-unload; call `unload` (or restart the server) to free the memory. A failed encode does not unload the model.
- `obrian run` differs deliberately: it unloads the model when inference finishes, whether it succeeded or failed.

### Security

- Binds `127.0.0.1` by default. Non-loopback `--host` requires `--allow-remote` **and** `--api-key`; the only escape is the explicit `--allow-insecure-remote` dev flag, which prints a prominent warning.
- `--api-key` (or `OBRIAN_API_KEY`) requires `Authorization: Bearer <key>` or `X-API-Key` on every `/api/*` route except `/api/health` (constant-time comparison).
- `--input-dir` (default: cwd) allowlists recording paths; symlinks are resolved before the check, so escapes, `..` traversal and directories are rejected. `create_app()` without an explicit allowlist defaults to the working directory — arbitrary filesystem reads are not possible.
- Request bodies over 10 MB are rejected with 413, measured on the actual received bytes (chunked/missing Content-Length cannot bypass it).

## Python SDK

```python
from obrian import BrainRuntime
from obrian.sdk import BrainClient   # requires [sdk] extra (httpx)

# in-process — full tensor output
runtime = BrainRuntime()
handle = runtime.load("biot-six-datasets", device="auto")
result = handle.encode(recording)               # recording: BrainRecording
runtime.unload("biot-six-datasets")

# remote — metadata only
with BrainClient("http://127.0.0.1:11435") as c:
    c.health(); c.list_models(); c.load("biot-six-datasets")
    out = c.encode("biot-six-datasets", "rec.fif", modality="eeg", channels=["Fp1","Fp2"])
```
