All runtime errors derive from `OpenBrainError`. The CLI prints `error: <message>` to stderr; the REST API maps them to HTTP 400.

## Exception types

| Exception | Meaning |
| --- | --- |
| `OpenBrainError` | Base class for all runtime errors |
| `ModelNotFoundError` | Model id not in the registry — `obrian search` lists valid ids |
| `ModelNotInstalledError` | Known but not pulled — run `obrian pull <id>` |
| `AlreadyInstalledError` | `obrian pull` on an installed model — `obrian rm` first |
| `DownloadError` | Checkpoint download failed (network, HF auth, …) |
| `IntegrityError` | Downloaded artifact failed SHA-256 verification |
| `DeviceError` | Requested device unavailable |
| `ModelDependencyError` | Missing optional dependency — the message names the extra to install (e.g. `[braindecode]`, `[serve]`) |
| `ValidationError` | Bad modality, channel name, input shape, sampling rate, file format or unsupported device — never silently worked around |
| `NotLoadedError` | `unload`/`encode`/`get_loaded` on a model that isn't loaded — `load()` first |
| `UnsupportedCapabilityError` | Task not in the manifest's `capabilities` (v0.1: only `encode` exists) |

## `obrian inspect` errors

Default `obrian inspect MODEL` is metadata-only: it reads the manifest and pull-time metadata, never downloads weights, creates a runtime or loads a checkpoint. Adapter problems are reported as structured evidence instead of a traceback:

```json
{
  "adapter": {
    "status": "missing_dependency",
    "info": null,
    "error": {
      "stage": "adapter_import",
      "category": "missing_dependency",
      "type": "AdapterImportError",
      "message": "Could not import adapter module 'torch': No module named 'torch'",
      "missing_module": "torch"
    }
  }
}
```

| `category` | Meaning | Fix |
| --- | --- | --- |
| `missing_dependency` | An optional package the manifest declares is absent | Install the extra named by the canonical install command in the message |
| `metadata_unavailable` | The manifest has no usable `adapter.module`/`adapter.class`, or the class is missing | Fix the manifest/adapter mapping |
| `import_failure` | Importing the adapter module raised, but not because of a declared optional dependency | Adapter bug — check the message |
| `implementation_error` | Adapter construction or `get_info()` raised | Adapter bug — check the message |

Messages are flattened to one line and the user's home directory is replaced with `~`; environment detail is not leaked. `--json` emits the same object.

`obrian inspect MODEL --runtime` is the explicit opt-in path that loads weights. It always attempts to unload afterwards and reports `loaded`, `unloaded`, and any `warnings` (for example an unload failure). A load or `get_info()` failure exits non-zero and still records the structured error.

## Exit codes (CLI)

| Code | Meaning                                    |
| ---- | ------------------------------------------ |
| 0    | Success (including declined confirmations) |
| 1    | Runtime error — `OpenBrainError` on stderr |
| 2    | Usage error — bad flags/arguments (typer)  |

## HTTP mapping (REST)

- `OpenBrainError` → **400** `{error: "…"}`
- Unknown model id → **404**
- Missing `input.path` / invalid body → **422**

The Python SDK's `BrainClient` surfaces these as `httpx.HTTPStatusError` via `raise_for_status()`.

## Troubleshooting

| Symptom | Fix |
| --- | --- |
| `ModelDependencyError` on run/inspect | Install the extra named in the message — e.g. `uv tool install 'obrian[models,braindecode] @ https://github.com/hieudoanm/obrian/releases/download/latest/obrian.tar.gz'` |
| `requires the 'serve' extra` | `uv tool install 'obrian[serve] @ https://github.com/hieudoanm/obrian/releases/download/latest/obrian.tar.gz'` before `obrian serve` |
| Unsupported file format | Check the extension — see [formats](/docs/reference/formats/) |
| Modality not supported | Pass `-m` to override, or check the manifest's modalities on `obrian show <id>` |
| Channel errors | Names must match the recording exactly — list them via MNE or pass `-c` with the right subset |
| Out of disk / slow pull | Weights land in `~/.obrian/models/` — set `OBRIAN_HOME` to relocate; HF cache via `HF_HOME` |
| Gated HF repo | `huggingface-cli login` or set `HF_TOKEN` |
