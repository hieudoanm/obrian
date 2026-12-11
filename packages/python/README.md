# OBrian (`obrian`)

**OBrian — the omni runtime for open brain foundation models.** Run pretrained brain foundation models locally — the Ollama experience for EEG, MEG, iEEG, fMRI and fNIRS. One CLI (`obrian`), a Python SDK and a local REST API, all sharing the same in-process runtime.

This package ships:

- **`obrian` CLI** — discover, pull, inspect, run and serve models.
- **`obrian` Python package** — registry, model lifecycle, recording loaders, adapters, REST API, and the researcher-facing SDK (`BrainRuntime`, `BrainRecording`, `BrainDataset`, `BrainPipeline`, `BrainComparator`, `BrainResult`, `BrainClient`).

> **Not on PyPI yet.** Install from the GitHub release assets — `latest` is a rolling build, `v*` tags are immutable.

---

## Install

```bash
# core only (CLI + registry + NumPy recordings)
uv tool install 'obrian @ https://github.com/hieudoanm/obrian/releases/download/latest/obrian.tar.gz'

# or work in the repo
cd packages/python && uv sync --extra dev --extra serve --extra sdk --extra hf
```

### Optional extras

| extra | installs | needed for |
| --- | --- | --- |
| `hf` | `huggingface_hub` | `obrian pull` of Hugging Face checkpoints (most models) |
| `models` | `torch`, `mne` | `.fif/.edf/...` inputs via MNE and real adapter inference |
| `braindecode` | `braindecode` | all braindecode-port adapters (BIOT, CBraMod, BENDR, …) |
| `universal-brain` | upstream `universal-brain` git package | `universal-brain-*` models |
| `brainlm` | `transformers`, `torch` | `brainlm` (fMRI parcellated) |
| `brainof` | `torch`, `timm`, `einops` | `brainof` |
| `bids` | `mne-bids`, `mne` | `BrainDataset.from_bids` |
| `benchmark` | `matplotlib`, `pandas`, `scikit-learn` | `obrian.benchmark` plots, summary frames, PCA/UMAP embedding views |
| `serve` | `fastapi`, `uvicorn` | `obrian serve` REST API |
| `sdk` | `httpx` | `BrainClient` / `AsyncBrainClient` |
| `dev` | `pytest`, `pytest-mock`, `ruff`, `mypy` | running the test suite |

Model-specific extras (`universal-brain`, `brainlm`, `brainof`, `braindecode`) must be installed **in addition** to `models` — e.g. `obrian[models,braindecode]`.

Base dependencies are deliberately small: `typer`, `rich`, `pydantic`, `pyyaml`, `numpy`, `scipy` (used by `BrainRecording.resample`).

---

## CLI

```bash
obrian --version
obrian search [query] [--json]          # search the registry (name, id, modality)
obrian pull <model>                     # download + verify checkpoint → ~/.obrian/models/
obrian list [--json]                    # installed models
obrian show <model>                     # manifest: modalities, devices, licence, verification
obrian inspect <model>                  # metadata only — no weights needed
obrian inspect <model> --runtime        # live diagnostics (loads weights, always unloads)
obrian run <model> -i rec.fif [options] # one-shot inference; unloads afterwards
obrian ps [--json]                      # models held by live processes (pid-tagged)
obrian rm <model> [-y]                  # delete model + checkpoints
obrian serve [options]                  # REST API (see below)
```

`obrian run` options:

```bash
obrian run biot-six-datasets -i sub-01.edf -m eeg -d auto \
    -c Fp1,Fp2,... \
    -o embeddings.npz --metadata provenance.json --json
```

- `-i/--input` recording file (`.fif .edf .bdf .vhdr .snirf .nir .hdr .npy .npz`)
- `-m/--modality` override (`eeg|meg|ieeg|fnirs|fmri`)
- `-d/--device` `cpu | mps | cuda[:N] | auto`
- `-c/--channels` comma-separated subset (recordings whose channel count differs from the checkpoint)
- `-o/--output` `.npz` export of array outputs; `--metadata` provenance JSON
- `--task` currently only `encode`

Exit codes and error messages come from the shared `OpenBrainError` hierarchy; `--json` gives machine-readable output on `search`, `list`, `ps`, `run`.

---

## Python SDK

```python
from obrian import (
    BrainRuntime,
    BrainRecording,
    BrainDataset,
    BrainPipeline,
    BrainComparator,
    BrainResult,
    BatchResult,
)
```

Remote access: `from obrian.sdk import BrainClient, AsyncBrainClient`.

### BrainRuntime — lifecycle

```python
runtime = BrainRuntime()  # or BrainRuntime(config)

runtime.list_models()  # manifests in the registry
runtime.get_model("biot-six-datasets")
runtime.device_info()  # detected torch devices

with runtime.load("biot-six-datasets", device="auto") as model:
    result = model.encode(recording)
# unloaded on exit — only when the last active `with` releases it

runtime.loaded_ids()  # currently loaded model ids
runtime.get_loaded("biot-six-datasets")
runtime.unload("biot-six-datasets")
runtime.close()  # == runtime.shutdown(); unloads everything it owns

with BrainRuntime() as rt:  # close() on exit
    ...
```

Ownership rules:

- `with runtime.load(...)` unloads on exit **only when it is the last active context** for that model — nested `with` blocks on the same handle are refcounted.
- Plain `runtime.load()` without `with` stays loaded until `runtime.unload()`/`runtime.close()` **or** `handle.unload()` — the handle updates the runtime registry either way.
- `handle.unload()` is idempotent; `encode`/`encode_batch` on an unloaded handle raise `NotLoadedError`.
- `runtime.load(id, device=...)` returns the existing handle when the resolved device matches; a different resolved device raises `ValidationError` (unload first).

### BrainRecording — recordings in

```python
rec = BrainRecording.from_file("subject01.edf", modality="eeg")
rec = BrainRecording.from_array(
    data, modality="eeg", sampling_rate=256, channel_names=["Fp1", "Fp2"]
)
rec = BrainRecording.from_mne(raw)  # MNE Raw → array-backed (needs mne)
```

`from_array` requires an explicit `sampling_rate` — the SDK never guesses rates or units. `from_mne` auto-detects modality from MNE channel types and rejects conflicting overrides.

Inspection (all derived from real metadata — `None` when underivable, never guessed):

```python
rec.info()  # dict: modality, rates, counts, channels, units, source, metadata
rec.validate()  # structural checks, returns self
rec.findings()  # list[ValidationFinding] — all problems, never raises
rec.n_channels / rec.n_samples / rec.duration / rec.modality / rec.sampling_rate
rec.shape / rec.dtype / rec.is_loaded / rec.source
```

Transformations return **new** recordings; the original is never mutated. Every operation is appended to `metadata["operations"]` so it shows up in provenance.

```python
sub = rec.select_channels(["Fp1", "Fp2"])
low = win.resample(128)  # scipy.signal.resample; needs known rate + array data
seg = rec.crop(start=0, stop=30)
```

Transformations require **array-backed** data — file-backed recordings raise a clear error (materialise via MNE/numpy first). No filtering or normalisation is ever applied implicitly. `resample(sr)` defaults to FFT resampling; `resample(sr, method="polyphase")` uses `resample_poly` for better edge behaviour. Every op in `metadata["operations"]` records parameters, timestamp, obrian version, and input/output shapes + rates.

Supported file formats: `.npy`/`.npz` (NumPy, sidecar-driven metadata), and MNE-readable `.fif .edf .bdf .vhdr .snirf .nir .hdr` (loaded lazily — `data` stays a path until an adapter reads it). `.nii/.nii.gz/.gii/.mgz` are recognised but rejected with a clear message.

### BrainResult — typed results out

`handle.encode()` returns a `BrainResult` — a typed, `Mapping`-compatible view over the canonical result dict, so `result["output"]` keeps working:

```python
result = model.encode(rec)

result.model / result.model_version / result.task
result.output / result.metadata / result.provenance / result.duration_seconds
result.embeddings / result.tokens  # None unless the adapter produced them
result.output_shape / result.output_dtype
result.to_dict() / result.to_json()  # JSON-safe: arrays → shape/dtype descriptors
result.save("embeddings.npz")  # dtype/shape-preserving; tensors → CPU
result.save("result.obrian")  # full bundle → BrainResult.load() round-trips
result.save_metadata("provenance.json")
```

`save()` moves torch tensors to CPU and writes atomically. `.obrian` is a versioned zip (`result.json` + `arrays.npz`) preserving arrays, metadata and provenance — no pickle. `.npz` is the lossy array-only export. Tensors on GPU are handled; there is no unsafe deserialisation anywhere.

### ModelHandle — introspection

```python
model.info()  # manifest facts + live device state
model.name / model.version
model.capabilities()  # e.g. ["encode"] — implemented task list
model.capabilities_detail  # ModelCapabilities: typed contract + verification levels
model.supported_modalities()  # e.g. ["eeg", "fnirs"]
model.device_info()  # DeviceInfo(requested/resolved/backend)
model.is_loaded / model.manifest / model.id
model.encode(rec, **params)  # params forwarded to the adapter (e.g. windows)

# compatibility inspection — conservative, never transforms data
report = model.compatibility(rec)
report.status  # compatible | requires_preprocessing | incompatible | unknown
report.findings  # per-field findings with expected/actual + suggested action
report.to_dict() / report.to_json()
```

### Batch inference

```python
batch = model.encode_batch(
    recordings,  # any iterable of BrainRecording — consumed lazily
    continue_on_error=True,  # default False: first failure raises
    on_progress=lambda done, total, result: print(f"{done}/{total}"),
)
# `total` in on_progress is None for iterables without len()

batch.total  # len(results)
batch.succeeded / batch.failed
batch.results  # list[BrainResult | BatchStub | None], input order
batch.failures  # list[BatchFailure]: index, error_type, message
batch.duration_seconds
```

Bounded memory for large datasets:

```python
batch = model.encode_batch(
    dataset,
    continue_on_error=True,
    retain_results=False,  # BatchStub per rec (id+shape+timing), arrays dropped
    output_dir="results/",  # stream <id>.npz + <id>.provenance.json per rec
)
```

Execution is **sequential** — recordings may differ in channels, rate and duration; nothing is stacked. Each result keeps its own provenance.

### BrainDataset — recording collections

Lazy collection — entries hold paths + sidecar metadata, recordings load on access:

```python
ds = BrainDataset.from_directory("./recordings", recursive=True, pattern="*.edf")
ds = BrainDataset.from_files(["sub-01.edf", "sub-02.edf"], ids=["a", "b"])
ds = BrainDataset.from_bids("bids_root/")  # MNE-BIDS — needs `obrian[bids]`

len(ds)
ds[0]
ds[0:2]
iter(ds)  # each access loads one recording
ds.entries  # metadata-only view, nothing loaded
ds.recordings  # eager — prefer iteration for large sets
ds.filter(modality="eeg", subject="sub-01")
ds.validate()  # per-file load report, never raises
ds.metadata  # counts, modalities, subjects, skipped files
```

**Sidecars**: `<file>.json` may carry `subject`, `session`, `labels`, `metadata` plus the channel keys the NumPy loader understands (`sampling_rate`, `modality`, `units`, `channel_names`, `channel_units`). Subject and session are _never_ inferred from filenames. Deterministic ordering: directory scans are sorted; `from_files` preserves list order. `from_bids` maps BIDS entities onto entries via `mne_bids.find_matching_paths`. `ds.save_manifest("ds.json")` / `BrainDataset.from_manifest(...)` round-trips entry metadata (paths + sidecar fields, never signal data). Unsupported neuroimaging files (`.nii`, `.nii.gz`, `.gii`, `.mgz`, CIFTI) are reported in `metadata["skipped"]`, not silently ignored.

### BrainPipeline — one call, file → result

```python
pipe = BrainPipeline(runtime, model="biot-six-datasets", device="auto", output_dir="./outputs")

result = pipe.run("subject01.edf")  # or a BrainRecording
batch = pipe.run(dataset)  # → BatchResult, per-rec .npz+provenance
```

`run()` also accepts per-call overrides (`model=`, `device=`, `modality=`, `output_dir=`, `retain_results=`, `**params`). Dataset runs stream recordings (never preload the whole set), use `continue_on_error=True`, and stream `<id>.npz` + `<id>.provenance.json` per recording to `output_dir` as each finishes. No preprocessing is added — the pipeline only orchestrates load → encode → optional export.

### BrainComparator — compare facts, not similarity

```python
comp = BrainComparator(runtime)
cmp = comp.run(["biot-six-datasets", "eegpt", "labram"], recording)

cmp.summary()  # per-model: status, shape, dtype, duration, device, compatibility, error
cmp.results  # list[ModelRun]
cmp.to_dict() / cmp.save("./comparison/")  # comparison.json + per-model npz/provenance
```

Each model runs in its own `with runtime.load(...)` block — unloaded after use, failures isolated per model. Missing models/dependencies are reported as `status="error"` rows, not crashes. The comparison records shapes, dtypes, timing, device, checkpoint revisions and verification status — **never** cross-model similarity (outputs are not assumed comparable).

### Benchmark Lab — reproducible multi-model benchmarking

```python
from obrian.benchmark import Benchmark, BenchmarkConfig, BenchmarkResult

benchmark = Benchmark(
    runtime=runtime,
    recording=recording,  # BrainRecording or a file path
    models=["cbramod", "eegpt", "labram"],
    config=BenchmarkConfig(device="cpu", warmup_runs=1, measured_runs=3),
)
results = benchmark.run()  # sequential; per-model failures isolated
results.summary_frame()  # pandas table (benchmark extra)
results.plot_latency()  # 16:9 matplotlib figure
results.plot_memory()  # process-RSS delta, honestly labelled
results.plot_output_dimensions()
results.plot_embeddings(method="pca")  # per-model, needs multi-row outputs
results.export_figures("figs", formats=("png", "svg"))  # 16:9 for sharing

bundle = results.save("run.obrian")  # self-contained .obrian bundle
reloaded = BenchmarkResult.load(bundle)  # config + provenance + measurements
```

- Compatibility is checked **before** loading: `incompatible` → skipped, `requires_preprocessing` → skipped with the needed transform named, `unknown` → runs with a warning (`strict_compatibility=True` skips those too).
- Load time, warm-up and measured latency are separate; warm-up never enters the stats. Memory is a process-RSS delta labelled with its method — never a per-model allocation claim, never invented GPU numbers.
- One model's failure doesn't erase the others; `continue_on_error=False` aborts the run instead. `benchmark.cancel()` stops between models/runs.
- Runnable notebooks: `examples/benchmark/compare_eeg_models.ipynb`, `compare_meg_models.ipynb`. Full docs: `docs/benchmark-lab.md`.

### Remote client — sync and async

```python
from obrian.sdk import BrainClient, AsyncBrainClient

with BrainClient("http://127.0.0.1:11435", api_key="...") as c:
    c.health()  # {"status", "loaded"}
    c.version() / c.list_models() / c.get_model("biot-six-datasets")
    c.load("biot-six-datasets", device="auto")
    c.encode("biot-six-datasets", "/server/path/rec.edf", modality="eeg")
    c.unload("biot-six-datasets")

async with AsyncBrainClient("http://127.0.0.1:11435") as c:
    await c.health()
```

- Every response is status-checked: HTTP errors raise `RemoteAPIError` (with `status_code` + `request_id`), connection failures raise `RemoteConnectionError`, malformed bodies raise `RemoteAPIError` too.
- `encode` takes a **server-local path** — files are not uploaded.
- `X-Request-ID` is sent on every request; `api_key` maps to `Authorization: Bearer` (or the server's `X-API-Key`).

### Errors

```txt
OpenBrainError
├── ModelNotFoundError / ModelNotInstalledError / AlreadyInstalledError
├── DownloadError / IntegrityError / DeviceError / ModelDependencyError
├── AdapterMetadataError / AdapterImportError
├── ValidationError
│   ├── RecordingValidationError      (RecordingError)
│   └── RecordingFormatError          (RecordingError)
├── NotLoadedError / UnsupportedCapabilityError
├── ModelExecutionError
│   └── BatchExecutionError
├── PipelineError / ComparatorError / ResultSerializationError
└── RemoteConnectionError / RemoteAPIError (JobNotFoundError — reserved)
```

All exceptions derive from `obrian.core.exceptions.OpenBrainError` and are importable from there.

### Lifecycle

```python
runtime.close()  # unload every loaded model, release resources — idempotent
runtime.shutdown()  # alias of close()
with BrainRuntime() as rt:
    ...  # close() on exit
```

---

## REST API

```bash
obrian[serve] install, then:
obrian serve --port 11435                  # binds 127.0.0.1 only
obrian serve --host 0.0.0.0 --api-key KEY  # remote bind REQUIRES auth
obrian serve --input-dir /data/recordings  # allowlist recording dirs (repeatable)
```

Endpoints:

| method | path | notes |
| --- | --- | --- |
| `GET` | `/api/version` `/api/health` | version; health + loaded models (`/health` is auth-exempt) |
| `GET` | `/api/models` `/api/models/{id}` | registry / manifest metadata |
| `POST` | `/api/models/{id}/load` `/unload` | `{"params": {"device": "auto"}}` |
| `POST` | `/api/encode` | `{model, input:{path}, modality?, device?, params?}` → metadata + output shape/dtype (raw tensors stay server-side) |

Security: non-loopback binds refused without `--allow-remote`; `--api-key`/`OBRIAN_API_KEY` enforces Bearer or `X-API-Key` auth; `--input-dir` allowlists recording paths (symlink-resolved, traversal rejected, default cwd); request bodies capped at 10 MB while streaming.

---

## Configuration & data layout

Everything lives under one root — `~/.obrian` by default:

```txt
~/.obrian/
├── config.yaml            # optional user config
├── models/<id>/           # pulled checkpoints + metadata.json (revisions, sha256)
│   └── registry.json      # local install registry
├── cache/                 # download cache
├── logs/
└── runtime-state.json     # pid-tagged loaded-model state (`obrian ps`)
```

- `OBRIAN_HOME` (legacy `OPEN_BRAIN_HOME`) overrides the root; if `~/.obrian` doesn't exist but `~/.open-brain` does, the legacy dir is reused automatically.
- Pulls are transactional: download to temp dir → verify → rename; a failed pull leaves nothing installed.
- Every artifact records requested + resolved upstream revision and SHA-256 fingerprints; manifests pin HF commit SHAs.

---

## Models

| No. | Model | EEG | MEG | iEEG | fMRI | fNIRS | Capabilities | Notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 01 | `universal-brain-base` | Supported | Supported | Supported | Supported | Supported | encode | Meta encoder; needs `universal-brain` extra; only EEG inference verified — meg/ieeg/fnirs/fmri declared but untested |
| 02 | `biot-six-datasets` | Supported | - | - | - | - | encode | braindecode port; 18ch @200 Hz, 5 s windows |
| 03 | `cbramod` | Supported | - | - | - | - | encode | braindecode port; 19ch @200 Hz, 30 s windows |
| 04 | `bendr` | Supported | - | - | - | - | encode | braindecode port; 20ch @250 Hz, 4 s windows |
| 05 | `brainbert` | - | - | Supported | - | - | encode | braindecode port; 2048 Hz, 1 s windows, any channel count |
| 06 | `brant` | - | - | Supported | - | - | encode | braindecode port; 16ch @250 Hz, 90 s windows, ~508M params |
| 07 | `labram` | Supported | - | - | - | - | encode | braindecode port; 200 Hz, channel-name matching, 1 s patches |
| 08 | `brainomni-base` | Supported | - | - | - | - | encode | MIT; 256 Hz, 19-ch default montage; upstream publishes MEG too, but the v0.1 adapter implements EEG only |
| 09 | `brainlm` | - | - | - | Supported | - | encode | ViT-MAE on A424 parcels as `(424, T)` `.npy` — no CIFTI/NIfTI ingestion yet; needs `brainlm` extra |
| 10 | `brainof` | Supported | Supported | - | Supported | - | encode | Brain-OF (NeurIPS 2026); any channel count, 256-d embeddings; needs `brainof` extra; only EEG verified — meg/fmri untested |
| 11 | `reve` | Supported | - | - | - | - | encode | 4-D electrode-position encoding, arbitrary montages; 200 Hz; REVE Responsible Use weights |
| 12 | `luna` | Supported | - | - | - | - | encode | topology-agnostic latent queries, linear in channels; 256 Hz; CC BY-ND weights |
| 13 | `eegpt` | Supported | - | - | - | - | encode | braindecode port; 62-ch fixed montage, 256 Hz, 4 s windows |
| 14 | `codebrain` | Supported | - | - | - | - | encode | braindecode port; 19ch @200 Hz, 30 s windows |
| 15 | `neurorvq` | Supported | - | - | - | - | encode | braindecode port; 19ch @200 Hz, 4 s windows; CC BY-NC weights |
| 16 | `eegdino-small` | Supported | - | - | - | - | encode | braindecode port; 19ch @200 Hz, 5 s windows, small |
| 17 | `eegdino-medium` | Supported | - | - | - | - | encode | braindecode port; 19ch @200 Hz, 5 s windows, medium |
| 18 | `epint` | Supported | - | - | - | - | encode | braindecode port; channel-independent, 256 Hz, 12 s windows |
| 19 | `mirepnet` | Supported | - | - | - | - | encode | braindecode port; 45-ch montage, 250 Hz, 4 s, 8-30 Hz band-pass |
| 20 | `biot-prest` | Supported | - | - | - | - | encode | BIOT variant; 16 ch, 200 Hz, 5 s windows |
| 21 | `biot-shhs` | Supported | - | - | - | - | encode | BIOT variant; 18 ch, 200 Hz, 5 s windows |
| 22 | `jungmae` | - | - | - | - | Supported | encode | fNIRS MAE; 40 ch (20 HbO/HbR pairs), 5 Hz, 12 s |
| 23 | `sleepfm` | Supported | - | - | - | - | encode | PSG foundation model (EEG path); 128 Hz, 30 s |
| 24 | `brainomni-tiny` | Supported | - | - | - | - | encode | BrainOmni compact variant; 256 Hz, 2 s, needs positions |
| 25 | `steegformer-small` | Supported | - | - | - | - | encode | MAE transformer; any channels, 128 Hz, ~7.8 s |
| 26 | `steegformer-base` | Supported | - | - | - | - | encode | 85M variant |
| 27 | `steegformer-large` | Supported | - | - | - | - | encode | 302M variant |
| 28 | `steegformer-largev2` | Supported | - | - | - | - | encode | 302M, 256-slot vocab |
| 29 | `signaljepa-pretrained` | Supported | - | - | - | - | encode | 19-ch montage, 128 Hz, 2 s |
| 30 | `signaljepa-prelocal` | Supported | - | - | - | - | encode | Signal-JEPA PreLocal variant |
| 31 | `sleepfmstager` | Supported | - | - | - | - | encode | SleepFM + staging head, 4 ch, 30 s |
| 32 | `pratibha2` | Supported | - | - | - | - | encode | 19-ch montage, 200 Hz, 5 s |
| 33 | `megxl` | - | Supported | - | - | - | encode | 306-ch Neuromag, 50 Hz, 150 s |
| 34 | `mvpformer-s` | - | - | Supported | - | - | encode | SWEC-pretrained, 32 ch, 512 Hz, 20 s |
| 35 | `duin` | - | - | Supported | - | - | encode | sEEG speech, 10 ch, 1000 Hz, 3 s |
| 36 | `mapa` | - | - | Supported | - | - | encode | Brain Treebank, 4 ch, 2048 Hz, 1 s |
| 37 | `mvpformer-s-swec` | - | - | - | - | - | encode | MVPFormer-S SWEC variant; 32 ch, 512 Hz, 20 s |
| 38 | `mvpformer-s-fnusa` | - | - | - | - | - | encode | MVPFormer-S FNUSE variant; same contract |
| 39 | `mvpformer-s-mayo` | - | - | - | - | - | encode | MVPFormer-S MAYO variant; same contract |
| 40 | `mvpformer-m-pretrained` | - | - | - | - | - | encode | MVPFormer-M (2048-d, 24 layers); same contract |
| 41 | `mvpformer-m-swec` | - | - | - | - | - | encode | MVPFormer-M SWEC variant; same contract |
| 42 | `signal-jepa` | Supported | - | - | - | - | encode | 62-ch pretrain-aligned montage, 128 Hz, 2 s |
| 43 | `signal-jepa-without-chans` | Supported | - | - | - | - | encode | channel-agnostic, fixed 19-ch montage, 128 Hz, 2 s |
| 44 | `samba-2s` | Supported | - | - | - | - | encode | SAMBA-2s, 94-ch montage, 128 Hz, 2 s |
| 45 | `samba-100s` | Supported | - | - | - | - | encode | SAMBA-100s, 94-ch montage, 128 Hz, 100 s |
| 46 | `braintokenizer` | Supported | - | - | - | - | encode | BrainOmni stage-1 VQ tokenizer, 19 ch, 256 Hz, 2 s |
| 47 | `geonirs-base` | - | - | - | - | Supported | encode | fNIRS foundation model; any HbO/HbR pairs, 5 Hz, 30 s |
| 48 | `bbl` | - | Supported | - | - | - | encode | BBL MEG backbone, 306-ch Elekta FIF order, 250 Hz, 0.5 s |
| 49 | `universal-brain-xtiny` | Supported | Supported | Supported | Supported | Supported | encode | Universal Brain XTiny; same upstream pipeline as base |
| 50 | `universal-brain-tiny` | Supported | Supported | Supported | Supported | Supported | encode | Universal Brain Tiny; same upstream pipeline as base |
| 51 | `universal-brain-small` | Supported | Supported | Supported | Supported | Supported | encode | Universal Brain Small; same upstream pipeline as base |
| 52 | `geonirs-large` | - | - | - | - | Supported | encode | GeoNIRS-Large; any HbO/HbR pairs, 5 Hz, 30 s, geometry from locs |
| 53 | `signaljepa-contextual` | Supported | - | - | - | - | encode | Signal-JEPA Contextual; fixed 19-ch, 128 Hz, 2 s |
| 54 | `signaljepa-postlocal` | Supported | - | - | - | - | encode | Signal-JEPA PostLocal; any channels, 128 Hz, 2 s |
| 55 | `corteg-small` | - | - | Supported | - | - | encode | CORTEG-Small; 8 ch, 128 Hz, 1 s, positions from locs |
| 56 | `corteg-stanford-pooled` | - | - | Supported | - | - | encode | CORTEG Stanford pooled; same contract |
| 57 | `mtrenirs` | - | - | - | - | Supported | encode | MtReNIRS; any HbO/HbR pairs, 10 Hz, 10 s, coords+chromophore from locs |
| 58 | `diver-01s-tiny` | - | - | Supported | - | - | encode | DIVER-1 0.1s Tiny; any montage, 500 Hz, 1 s |
| 59 | `diver-1s-small` | - | - | Supported | - | - | encode | DIVER-1 1s Small; any montage, 500 Hz, 2 s |
| 60 | `zuna` | Supported | - | - | - | - | encode | ZUNA1.1; fixed 19-ch, 256 Hz, 1.5 s |

All braindecode models need the `braindecode` extra. EEG models accept `--channels name1,name2,...` when the recording's channel count differs from the checkpoint's. `reve` and `luna` additionally need an MNE file — they read electrode positions from the header (`.npy` input is rejected).

`obrian show <model>` prints each manifest's `verification` block — the per-modality status vocabulary is `implemented` / `tested` / `inference_verified` / `hardware_verified`.

## Verified

All 60 adapters have executed real-inference notebooks under `examples/models/single/` (executed on Apple Silicon MPS) plus a cross-model comparison in `examples/models/all.ipynb` and an SDK tour in `examples/models/sdk-tour.ipynb`. Verification is **per modality**: each notebook runs one modality (`eeg` for most models, `ieeg` for brainbert/brant/mvpformer-_/duin/mapa, `fmri` for brainlm, `meg` for megxl/bbl, `fnirs` for jungmae/geonirs-base/geonirs-large/mtrenirs, `ieeg` for corteg-_/diver-_, `eeg` for signaljepa-contextual/postlocal/zuna/universal-brain-_). Other published modalities are implemented and covered by weight-free tests but are not inference-verified — Universal Brain EEG does not imply MEG/iEEG/fNIRS/fMRI; Brain-OF EEG does not imply MEG/fMRI. BrainOmni publishes MEG upstream, but the v0.1 adapter implements EEG only. CPU and CUDA device paths exist but are not yet hardware-verified; per-modality status lives in each manifest's `verification` section (`obrian show <model>`).

## Development

```bash
cd packages/python
uv sync --frozen --extra dev --extra serve --extra sdk --extra hf
uv run pytest --cov=obrian --cov-fail-under=90   # unit + adapter-contract tests
uv run ruff check . && uv run ruff format .
```

See `AGENTS.md` (repo root and `packages/python/`) for architecture, conventions and the test-tier policy. Real-inference checks are the executed `examples/models/` notebooks — run manually, not in CI.

## Status

60 model adapters covering EEG, MEG, iEEG, fMRI (parcellated) and fNIRS, with structured preprocessing provenance, transactional checkpoint installs, a local REST API and Python SDK. Real inference is verified on Apple Silicon MPS for one modality per adapter; CPU and CUDA are supported but not yet hardware-verified.

## License

MIT for this code. Model weights keep their own licences (e.g. Universal Brain weights are CC BY-NC 4.0 — non-commercial use only).
