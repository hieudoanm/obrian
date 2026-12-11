# OBrian SDK

The Python SDK covers the whole local inference loop: recordings in, typed results out — in-process or through a remote server.

```python
from obrian import (
    BrainRuntime,
    BrainRecording,
    BrainDataset,
    BrainPipeline,
    BrainComparator,
    BrainResult,
    BatchResult,
    BatchStub,
    ModelCapabilities,
    CompatibilityReport,
    CompatibilityFinding,
    ValidationFinding,
)
```

Remote access lives under `obrian.sdk`:

```python
from obrian.sdk import BrainClient, AsyncBrainClient
```

---

## BrainRecording

The canonical in-memory representation of one recording. The payload stays opaque (`data` may be an ndarray or a file path); channel metadata, units, source info and provenance-adjacent metadata live alongside it.

### Constructors

```python
rec = BrainRecording.from_file("subject01.edf", modality="eeg")
rec = BrainRecording.from_array(
    data,  # np.ndarray, (channels, times) or (…, ch, times)
    modality="eeg",
    sampling_rate=256,
    channel_names=["Fp1", "Fp2"],
    channel_types=["eeg", "eeg"],  # optional
    channel_units=["V", "V"],  # optional
)
rec = BrainRecording.from_mne(raw)  # MNE Raw -> array-backed recording
```

`from_array` requires an explicit `sampling_rate` — the SDK never guesses rates or units. `from_mne` auto-detects modality from MNE channel types and rejects conflicting overrides.

### Inspection

```python
rec.info()  # dict: modality, rates, counts, duration, channels, source
rec.validate()  # raises on structural problems; returns self
rec.findings()  # list[ValidationFinding]: severity/field/message/action — never raises
rec.n_channels  # int | None  (None when not derivable — never guessed)
rec.n_samples  # int | None
rec.duration  # seconds | None
rec.sampling_rate
rec.modality
rec.shape  # tuple | None — (…, channels, times) convention
rec.dtype  # str | None
rec.is_loaded  # True when data is an in-memory ndarray
rec.source  # alias for source_path
```

`findings()` collects _every_ detectable problem (bad rate, channel-list length mismatches, duplicate channel names, NaN/inf in array data) as `severity="error"|"warning"` entries — use it for UI/reporting; `validate()` still raises on hard failures.

### Transformations

Return **new** recordings; the original is never mutated. Every operation is appended to `metadata["operations"]` so it shows up in provenance.

```python
sub = rec.select_channels(["Fp1", "Fp2"])
win = sub.crop(start=10.0, stop=40.0)
low = win.resample(128)
```

Transformations require **array-backed** data — file-backed recordings raise a clear error (materialise via MNE/numpy first). No filtering or normalisation is ever applied implicitly.

```python
low = win.resample(128)  # FFT resample (default)
low = win.resample(128, method="polyphase")  # resample_poly — better edges
```

Every entry in `metadata["operations"]` records the op parameters plus `recorded_at`, `obrian_version`, input/output shapes and sampling rates — enough to audit exactly what happened to the signal.

---

## BrainResult

`handle.encode()` returns a `BrainResult` — a typed, `Mapping`-compatible view over the canonical result dict, so `result["output"]` keeps working:

```python
result = model.encode(rec)

result.model  # "biot-six-datasets"
result.model_version
result.task  # "encode"
result.output  # adapter-native output (dict of arrays/tensors)
result.metadata  # modality, device, duration_seconds
result.provenance  # full provenance dict
result.duration_seconds

result.embeddings  # output["embeddings"] or None — never assumed
result.tokens  # output["tokens"] or None
result.output_shape
result.output_dtype
```

### Export

```python
result.save("embeddings.npz")  # all array outputs, dtype/shape preserved
result.save_metadata("provenance.json")  # provenance (or metadata) as JSON
result.to_dict()  # canonical dict (may hold tensors)
result.to_json()  # JSON-safe: arrays -> shape/dtype descriptors
```

`save()` moves torch tensors to CPU and writes atomically. Tensors on GPU are handled; there is no pickle/unsafe deserialisation anywhere.

Two export formats, clearly different:

```python
result.save("embeddings.npz")  # array outputs only — shape/dtype preserved, metadata lost
result.save("result.obrian")  # full bundle: arrays + metadata + provenance
restored = BrainResult.load("result.obrian")
```

`.obrian` is a zip (`result.json` + `arrays.npz`, format_version 1) — reload restores model id/version, task, output arrays (dtype/shape preserved, nested dicts/lists resolved), metadata and provenance. `BrainResult.load` rejects `.npz` and corrupt bundles with `ResultSerializationError`.

---

## ModelHandle

```python
with runtime.load("biot-six-datasets", device="auto") as model:
    result = model.encode(rec)
# model unloaded here — unless another `with` still holds it
```

Ownership rule: a `with` block unloads on exit only when it is the last active context for that model. Plain `runtime.load()` without `with` keeps the model loaded until `runtime.unload()`/`runtime.close()` — or `handle.unload()`, which updates the runtime registry too.

Introspection:

```python
model.info()  # manifest facts + live device
model.name / model.version
model.capabilities()  # e.g. ["encode"] — implemented task list
model.capabilities_detail  # ModelCapabilities: typed contract + verification levels
model.supported_modalities()  # e.g. ["eeg"]
model.device_info()  # resolved DeviceInfo
model.is_loaded
model.manifest  # full ModelManifest
```

### Compatibility inspection

```python
report = model.compatibility(rec)  # CompatibilityReport — never transforms data
report.status  # "compatible" | "requires_preprocessing" | "incompatible" | "unknown"
report.summary  # one-line verdict + finding counts
report.findings  # list[CompatibilityFinding]
report.to_dict() / report.to_json()
```

The inspector is deliberately conservative. It compares the manifest's _declared_ input contract (`input.sampling_rate_hz`, `channels.count`, `window.duration_seconds`, `units`) against recording metadata:

- wrong modality → `incompatible`
- rate/channel-count/window/units mismatch → `requires_preprocessing`, and each finding names the transform needed (`resample`, channel selection, explicit unit conversion) without applying it
- manifest missing an input contract, or modality implemented-but-unverified → `unknown`/info findings rather than a misleading "compatible"

`ModelCapabilities.modality_status(mod)` returns `"verified"` (real inference ran), `"declared"` (implemented, unverified), `"unsupported"` or `"unknown"` — missing data never reads as support.

### Batch inference

```python
batch = model.encode_batch(
    recordings,  # any iterable of BrainRecording — consumed lazily
    continue_on_error=True,  # default False: first failure raises
    on_progress=lambda done, total, result: print(f"{done}/{total}"),
    cancel_event=threading.Event(),  # optional: checked between recordings
)
# `total` in on_progress is None for iterables without len()

batch.total  # len(results)
batch.succeeded / batch.failed
batch.results  # list[BrainResult | BatchStub | None], input order
batch.successes  # only retained BrainResults
batch.stubs  # BatchStub entries when retain_results=False
batch.failures  # list[BatchFailure]: index, error_type, message
batch.duration_seconds
```

Execution is **sequential** — recordings may differ in channels, rate and duration; nothing is stacked. Each result keeps its own provenance.

#### Bounded-memory batches

```python
batch = model.encode_batch(
    dataset,  # lazy iterable — never materialised
    continue_on_error=True,
    retain_results=False,  # keep BatchStub (id + shape + timing), drop arrays
    output_dir="results/",  # stream each result to disk as it completes
)
# results/: <recording-id>.npz + <recording-id>.provenance.json
```

`retain_results=False` without `output_dir` discards output arrays entirely — use it when only counts/stubs matter. `output_dir` works with either retention mode.

`cancel_event` (a `threading.Event`) stops the batch cleanly between recordings: `batch.cancelled` is `True` and `batch.results` holds only the processed prefix, in input order — unprocessed inputs have no outcome entry.

---

## BrainDataset

Lazy collection — entries hold paths + sidecar metadata, recordings load on access:

```python
ds = BrainDataset.from_directory("./recordings", recursive=True)
ds = BrainDataset.from_files(["a.edf", "b.edf"], ids=["a", "b"])
ds = BrainDataset.from_bids("bids_root/")  # via MNE-BIDS — needs `obrian[bids]`

len(ds)  # 2
ds[0]  # BrainRecording (parsed now)
ds.entries  # metadata only — no data loaded
ds.recordings  # eager list (avoid for large datasets)
ds.metadata  # counts, modalities, subjects, skipped files
ds.filter(modality="eeg", subject="sub-01", session="ses-01")
ds.validate()  # per-file load report, never raises
```

**Sidecars**: `<file>.json` may carry `subject`, `session`, `labels`, `metadata` plus the channel keys the NumPy loader understands. Subject and session are _never_ inferred from filenames.

`from_bids` uses `mne_bids.find_matching_paths` (install the `bids` extra) and maps datatype directories to modalities; BIDS entities (`subject`, `session`, `task`, `run`) land on the entries — nothing is parsed by hand.

**Manifest persistence** (paths + metadata only, never signal data):

```python
ds.save_manifest("dataset.json")
restored = BrainDataset.from_manifest("dataset.json")  # relative paths resolve next to the manifest
```

---

## BrainPipeline

One-call runs over files, recordings or datasets:

```python
pipe = BrainPipeline(runtime, model="biot-six-datasets", device="auto", output_dir="./outputs")

result = pipe.run("subject01.edf", modality="eeg")  # -> BrainResult
batch = pipe.run(dataset)  # -> BatchResult
```

Dataset runs use `encode_batch(continue_on_error=True)`; `output_dir` streams `<id>.npz` + `<id>.provenance.json` per recording to disk as each finishes, and `retain_results=False` bounds memory the same way as `encode_batch`. No preprocessing is added — the pipeline only orchestrates load → encode → optional export.

---

## BrainComparator

Run several models over one recording and compare _facts_ — never similarity (outputs are not assumed comparable across models):

```python
comp = BrainComparator(runtime)
cmp = comp.run(["biot-six-datasets", "labram", "eegpt"], recording, device="cpu")

cmp.summary()  # per-model: status, shape, dtype, duration, device, compatibility
cmp.results  # list[ModelRun]
cmp.to_dict()
cmp.save("./comparison/")  # comparison.json + per-model npz/provenance
```

Each model runs in its own `with runtime.load(...)` block — unloaded after use, failures isolated per model. Before encoding, `handle.compatibility(rec)` is recorded on the run (`"compatible"`/`"requires_preprocessing"`/`"incompatible"`/`"unknown"`). Missing models/dependencies are reported as `status="error"` rows, not crashes.

---

## Remote client

```python
with BrainClient("http://127.0.0.1:11435", timeout=600, api_key="...") as c:
    # base_url/timeout default to OBRIAN_API_URL / OBRIAN_TIMEOUT env vars
    # (or http://127.0.0.1:11435 / 600s) when not passed explicitly
    c.health()  # {"status", "loaded": [...]}
    c.list_models()
    c.get_model("biot-six-datasets")
    c.load("biot-six-datasets", device="auto")
    c.unload("biot-six-datasets")
    c.encode("biot-six-datasets", "/server/path/rec.edf", modality="eeg")
```

- `encode` takes a **server-local path** — files are not uploaded.
- Every response is status-checked: HTTP errors raise `RemoteAPIError` (with `status_code` + `request_id`), connection failures raise `RemoteConnectionError`.
- `AsyncBrainClient` mirrors the same methods with `await`.

---

## Configuration

`Config` resolves the OBrian root directory and derived paths:

- `OBRIAN_HOME` (or legacy `OPEN_BRAIN_HOME`) env var → explicit `Config(root=...)` → `~/.obrian` (legacy `~/.open-brain` reused when present) → `~/.open-brain`.
- Derived dirs: `models/` (checkpoints + `registry.json`), `cache/`, `logs/`, `results/` (created by `ensure_dirs()`).

Runtime/client knobs (env var → built-in default; explicit constructor args win):

| setting             | env var          | default                  |
| ------------------- | ---------------- | ------------------------ |
| default device      | `OBRIAN_DEVICE`  | `auto`                   |
| API base URL        | `OBRIAN_API_URL` | `http://127.0.0.1:11435` |
| request timeout (s) | `OBRIAN_TIMEOUT` | `600`                    |

The library never configures the root logger; use `logging.getLogger("obrian")` to tune obrian's own loggers.

## Errors

```
OpenBrainError
├── RecordingError
│   ├── RecordingFormatError
│   └── RecordingValidationError      (also a ValidationError)
├── ValidationError
├── ModelLoadError                     (adapter init failed during load)
├── ModelExecutionError               (wraps adapter failures, keeps __cause__)
│   └── BatchExecutionError
├── PipelineError
├── ComparatorError
├── DatasetError                      (dataset construction/manifest/BIDS)
├── CompatibilityError                (inspection itself failed)
├── ResultSerializationError
├── RemoteConnectionError
└── RemoteAPIError                    (.status_code, .request_id)
    └── JobNotFoundError              (reserved — no job endpoints yet)
```

All exceptions derive from `obrian.core.exceptions.OpenBrainError` and are importable from there.

## Lifecycle

```python
with BrainRuntime() as rt:  # close() unloads every model on exit
    ...
rt.loaded_ids()  # currently loaded model ids
rt.get_loaded_models()  # list[ModelHandle]
rt.get_loaded("biot-six-datasets")
rt.search_models("eeg")  # substring over id/name/modalities
rt.search_models(
    modality="eeg", task="encode", status="stable", installed=True
)  # all filters optional, combined with AND
rt.status()  # {"loaded": [...], "n_loaded": n, "device": ...}
rt.pull("model-id")  # download + verify + atomic install (same path as `obrian pull`)
rt.is_installed("model-id")
rt.installed_models()  # InstalledModel records: manifest + path + size
rt.remove("model-id")  # delete installed files; registry entry kept
rt.close()  # == rt.shutdown()
```

**Thread safety**: `load`/`unload`/`close`/context-manager bookkeeping are serialised by a runtime lock; each `ModelHandle` additionally serialises `encode` against `unload`, so an unload waits for in-flight inference to finish instead of yanking weights mid-call. Concurrent `load()` of the same model returns the same handle; concurrent loads of different models are safe.

## Not implemented (yet)

- Remote batch/jobs endpoints and file upload — the REST API has no job lifecycle; the client does not fake one.
- Parallel batch inference — sequential is the reliable default; use `retain_results=False` + `output_dir` for bounded memory instead.
