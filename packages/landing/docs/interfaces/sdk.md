Two surfaces: `BrainRuntime` runs models in-process and returns real tensors; `BrainClient` is a thin httpx wrapper over the REST API that returns metadata + output shape/dtype only.

## Install

```bash
# in-process inference — add to your project
uv add 'obrian[hf,models,braindecode] @ https://github.com/hieudoanm/obrian/releases/download/latest/obrian.tar.gz'

# REST client
uv add 'obrian[sdk] @ https://github.com/hieudoanm/obrian/releases/download/latest/obrian.tar.gz'
```

## BrainRuntime

```python
from obrian import BrainRuntime

runtime = BrainRuntime()          # optional: BrainRuntime(Config(root=...))
runtime.device_info()             # -> DeviceInfo (resolved: cpu|mps|cuda)
runtime.list_models()             # -> list[ModelManifest]
runtime.get_model("biot-six-datasets")         # -> ModelManifest (raises if unknown)

handle = runtime.load("biot-six-datasets", device="auto")  # -> ModelHandle
runtime.loaded_ids()              # -> ["biot-six-datasets", ...]
runtime.unload("biot-six-datasets")
```

- `load()` is idempotent — loading an already-loaded model returns the same handle.
- `load()` requires the model pulled (`obrian pull`) and raises `ModelNotInstalledError` otherwise.
- Device resolution order: `cuda` > `mps` > `cpu`; the manifest's `supported_devices` is enforced.
- Loaded state is shared with the CLI and REST server through `runtime-state.json` — `obrian ps` sees SDK loads.

## ModelHandle & encode

```python
from obrian.data.formats import load_recording

recording = load_recording("rec.fif", modality="eeg")
result = handle.encode(recording, channels=["Fp1", "Fp2"])

# result keys:
#   model, model_version, task, output, metadata, provenance
print(result["output"]["shape"], result["output"]["dtype"])
print(result["metadata"])   # {modality, device, duration_seconds}
print(result["provenance"]) # reproducibility record
```

`encode()` validates capability and modality against the manifest before calling the adapter — mismatches raise `UnsupportedCapabilityError` / `ValidationError`, never silent coercion. Extra kwargs (e.g. `channels`) pass through to the adapter and are recorded in `provenance.inference_params`.

Adapters may return either a raw tensor or a dict with `tokens`/`shape`/`dtype` — both are supported by the REST layer's tensor-metadata serializer.

## BrainClient

Requires a running server: `obrian serve` (default `http://127.0.0.1:11435`, 600s timeout).

```python
from obrian.sdk import BrainClient

with BrainClient("http://127.0.0.1:11435") as c:
    c.version()                        # {"version": "..."}
    c.health()                         # {"status": "ok", "loaded": [...]}
    c.list_models()                    # manifest summaries + installed flag
    c.get_model("biot-six-datasets")
    c.load("biot-six-datasets", device="auto")      # {"model", "device"}
    out = c.encode("biot-six-datasets", "rec.fif", modality="eeg",
                   channels=["Fp1", "Fp2"])
    c.unload("biot-six-datasets")
```

`encode()` signature: `(model, path, modality=None, **params)` — extra params land in the request's `params` dict. Responses raise `httpx.HTTPStatusError` on 4xx/5xx; the API maps `OpenBrainError` to 400 and unknown models to 404 — see [REST API](/docs/interfaces/api/).

## Errors

All runtime errors derive from `OpenBrainError`. The full table is on the [errors page](/docs/reference/errors/); the ones you'll hit most:

| Error                    | When                                          |
| ------------------------ | --------------------------------------------- |
| `ModelNotFoundError`     | Unknown model id                              |
| `ModelNotInstalledError` | Registry knows it, checkpoint not pulled      |
| `NotLoadedError`         | unload/encode before load                     |
| `ValidationError`        | Bad modality, channels, input shape or format |
| `ModelDependencyError`   | Missing pip extra (message names it)          |
