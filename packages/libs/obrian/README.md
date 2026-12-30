# OBrian (`obrian`)

**OBrian — the omni runtime for open brain foundation models.** Run pretrained
brain foundation models locally — the Ollama experience for EEG, MEG, iEEG, fMRI
and fNIRS. One CLI (`obrian`), a Python SDK and a local REST API, all sharing
the same in-process runtime.

This package ships:

- **`obrian` CLI** — discover, pull, inspect, run and serve models.
- **`obrian` Python package** — registry, model lifecycle, recording loaders,
  adapters, REST API, and the researcher-facing SDK (`BrainRuntime`,
  `BrainRecording`, `BrainDataset`, `BrainPipeline`, `BrainComparator`,
  `BrainResult`, `BrainClient`).

> Published on [PyPI](https://pypi.org/project/obrian/) —
> `uv tool install obrian` or `pip install obrian`.

---

## Install

```bash
# core only (CLI + registry + NumPy recordings)
uv tool install 'obrian'

# or work in the repo
cd packages/libs/obrian && uv sync --extra dev --extra serve --extra sdk --extra hf
```

### Optional extras

| extra             | installs                                | needed for                                                                                     |
| ----------------- | --------------------------------------- | ---------------------------------------------------------------------------------------------- |
| `hf`              | `huggingface_hub`                       | `obrian pull` of Hugging Face checkpoints (most models)                                        |
| `models`          | `torch`, `mne`                          | `.fif/.edf/.set/...` inputs via MNE and real adapter inference                                 |
| `braindecode`     | `braindecode`                           | all braindecode-port adapters (BIOT, CBraMod, BENDR, …)                                        |
| `manas1`          | `transformers`, `torch`                 | `pratibha-1-small`, `pratibha-1-medium` (MANAS-1)                                              |
| `legend`          | `torch`, `einops`                       | `legend`                                                                                       |
| `eegmamba`        | `torch`, `einops`                       | `eegmamba`                                                                                     |
| `singlem`         | `torch`                                 | `singlem`                                                                                      |
| `mantis`          | `torch`, `einops`                       | `mantis-8m`                                                                                    |
| `labram-at-scale` | `torch`, `timm`, `einops`               | `labram-at-scale-*`                                                                            |
| `hear`            | `torch`, `timm`, `einops`               | `hear-*`                                                                                       |
| `brainmass`       | `torch`                                 | `brainmass`                                                                                    |
| `braincodes`      | `torch`, `mne`, `einops`                | `braincodes`                                                                                   |
| `brainsymphony`   | `torch`                                 | `brainsymphony`                                                                                |
| `swift`           | `torch`, `einops`, `monai`              | `swift`                                                                                        |
| `neuromamba`      | `torch`, `einops`                       | `neuromamba-*`                                                                                 |
| `physiowave-t`    | `torch`, `PyWavelets`                   | `physiowave-t`                                                                                 |
| `tfm-tokenizer`   | `braindecode`                           | `tfm-tokenizer`                                                                                |
| `leaf`            | `torch`, `transformers`, `einops`       | `leaf`                                                                                         |
| `lingsante-pulse` | `torch`, `safetensors`                  | `lingsante-pulse`                                                                              |
| `omni-eeg`        | `torch`, `safetensors`                  | `omni-eeg`                                                                                     |
| `universal-brain` | upstream `universal-brain` git package  | `universal-brain-*` models                                                                     |
| `brainlm`         | `transformers`, `torch`                 | `brainlm` (fMRI parcellated)                                                                   |
| `cortexmae`       | `cortex_mae`, `torch`                   | `cortexmae` (fMRI parcellated)                                                                 |
| `braingfm`        | `torch`                                 | `braingfm` (fMRI connectivity)                                                                 |
| `brainsemantoks`  | `einops`, `pyyaml`, `torch`             | `brainsemantoks`, `fmri-lm` (fMRI parcellated), `spera-eeg`, `neuralace-eeg` (EEG)             |
| `brainof`         | `torch`, `timm`, `einops`               | `brainof`                                                                                      |
| `nifti`           | `nibabel`                               | NIfTI/CIFTI/GIFTI ingestion (`.nii`, `.nii.gz`, `.dtseries.nii`, `.ptseries.nii`, `.func.gii`) |
| `xdf`             | `pyxdf`                                 | `.xdf` Lab Streaming Layer ingestion                                                           |
| `neo`             | `neo`                                   | Blackrock `.ns1`–`.ns6`/`.nev`, Plexon `.plx`, Neuralynx `.ncs` ingestion                      |
| `nwb`             | `pynwb`                                 | `.nwb` Neurodata Without Borders ingestion                                                     |
| `parcellate`      | `nibabel`, `nilearn`                    | atlas parcellation of voxel fMRI (`--parcellate`, Schaefer-100/400/1000)                       |
| `bids`            | `mne-bids`, `mne`                       | `BrainDataset.from_bids`                                                                       |
| `benchmark`       | `matplotlib`, `pandas`, `scikit-learn`  | `obrian.benchmark` plots, summary frames, PCA/UMAP embedding views                             |
| `serve`           | `fastapi`, `uvicorn`                    | `obrian serve` REST API                                                                        |
| `sdk`             | `httpx`                                 | `BrainClient` / `AsyncBrainClient`                                                             |
| `dev`             | `pytest`, `pytest-mock`, `ruff`, `mypy` | running the test suite                                                                         |

Model-specific extras (`universal-brain`, `brainlm`, `cortexmae`, `braingfm`,
`brainsemantoks`, `fmri-lm`, `spera-eeg`, `neuralace-eeg`, `brainof`,
`braindecode`, `manas1`, `legend`, `eegmamba`, `singlem`, `mantis`,
`labram-at-scale`, `physiowave-t`, `tfm-tokenizer`, `leaf`, `lingsante-pulse`,
`omni-eeg`, `hear`, `brainmass`, `braincodes`, `brainsymphony`, `swift`,
`neuromamba`, `denolem`, `mind-eeg`, `mnemodyn`, `lead`, `eegdm`) must be
installed **in addition** to `models` — e.g. `obrian[models,braindecode]`.

Base dependencies are deliberately small: `typer`, `rich`, `pydantic`, `pyyaml`,
`numpy`, `scipy` (used by `BrainRecording.resample`).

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
obrian bench [options]                  # frozen-embedding probe leaderboard → leaderboard.json
obrian serve [options]                  # REST API (see below)
```

`obrian run` options:

```bash
obrian run biot-six-datasets -i sub-01.edf -m eeg -d auto \
    -c Fp1,Fp2,... \
    -o embeddings.npz --metadata provenance.json --json
```

- `-i/--input` recording file
  (`.fif .edf .bdf .vhdr .snirf .nir .hdr .set .sqd .con .cnt .mff .lay .gdf .npy .npz`
  plus `.xdf`, `.nwb`, Blackrock/Plexon/Neuralynx and NIfTI/CIFTI/GIFTI with the
  matching extras)
- `-m/--modality` override (`eeg|meg|ieeg|fnirs|fmri`)
- `-d/--device` `cpu | mps | cuda[:N] | auto`
- `-c/--channels` comma-separated subset (recordings whose channel count differs
  from the checkpoint)
- `-o/--output` `.npz` export of array outputs; `--metadata` provenance JSON
- `--task` currently only `encode`

`obrian bench` runs the frozen-embedding probe benchmark (requires the
`benchmark` extra plus dataset packages — `moabb` for EEG, `nilearn` for fMRI;
fNIRS uses `mne` from the `models` extra):

```bash
obrian bench --device cpu -o leaderboard.json                 # all registered tasks
obrian bench --modalities eeg,fnirs,fmri -o leaderboard.json
```

Registered tasks: MOABB motor-imagery/P300 (EEG), OpenNeuro ds007554 N-back
(fNIRS), Haxby object-viewing parcellated to Schaefer-400 (fMRI), NEMAR nm000182
graphoelements (iEEG). MEG tasks are planned.

Each model's `encode()` embeddings are scored with a logistic-regression probe
over public datasets, producing a versioned `leaderboard.json` (schema
`obrian-leaderboard/1`) consumed by the landing `/leaderboard` page. Splits:
`within-subject` is a per-subject stratified split averaged across subjects
(MOABB/bci.report-style, no subject leakage); `pooled-mixed` shuffles across
subjects (kept for reference only); `cross-subject` is grouped K-fold by subject
and is the ranking metric. Windowed adapter outputs are mean-pooled over all
non-feature axes, so `(1, windows, dim)` tensors reduce to one vector per trial.
CI runs this in `workers.yaml` and uploads the JSON as an artifact; the landing
build fetches the latest artifact automatically.

Exit codes and error messages come from the shared `OpenBrainError` hierarchy;
`--json` gives machine-readable output on `search`, `list`, `ps`, `run`.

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

- `with runtime.load(...)` unloads on exit **only when it is the last active
  context** for that model — nested `with` blocks on the same handle are
  refcounted.
- Plain `runtime.load()` without `with` stays loaded until
  `runtime.unload()`/`runtime.close()` **or** `handle.unload()` — the handle
  updates the runtime registry either way.
- `handle.unload()` is idempotent; `encode`/`encode_batch` on an unloaded handle
  raise `NotLoadedError`.
- `runtime.load(id, device=...)` returns the existing handle when the resolved
  device matches; a different resolved device raises `ValidationError` (unload
  first).

### BrainRecording — recordings in

```python
rec = BrainRecording.from_file("subject01.edf", modality="eeg")
rec = BrainRecording.from_array(
    data, modality="eeg", sampling_rate=256, channel_names=["Fp1", "Fp2"]
)
rec = BrainRecording.from_mne(raw)  # MNE Raw → array-backed (needs mne)
```

`from_array` requires an explicit `sampling_rate` — the SDK never guesses rates
or units. `from_mne` auto-detects modality from MNE channel types and rejects
conflicting overrides.

Inspection (all derived from real metadata — `None` when underivable, never
guessed):

```python
rec.info()  # dict: modality, rates, counts, channels, units, source, metadata
rec.validate()  # structural checks, returns self
rec.findings()  # list[ValidationFinding] — all problems, never raises
rec.n_channels / rec.n_samples / rec.duration / rec.modality / rec.sampling_rate
rec.shape / rec.dtype / rec.is_loaded / rec.source
```

Transformations return **new** recordings; the original is never mutated. Every
operation is appended to `metadata["operations"]` so it shows up in provenance.

```python
sub = rec.select_channels(["Fp1", "Fp2"])
low = win.resample(128)  # scipy.signal.resample; needs known rate + array data
seg = rec.crop(start=0, stop=30)
```

Transformations require **array-backed** data — file-backed recordings raise a
clear error (materialise via MNE/numpy first). No filtering or normalisation is
ever applied implicitly. `resample(sr)` defaults to FFT resampling;
`resample(sr, method="polyphase")` uses `resample_poly` for better edge
behaviour. Every op in `metadata["operations"]` records parameters, timestamp,
obrian version, and input/output shapes + rates.

Supported file formats: `.npy`/`.npz` (NumPy, sidecar-driven metadata),
MNE-readable `.fif .edf .bdf .vhdr .snirf .nir .hdr` (loaded lazily — `data`
stays a path until an adapter reads it), and neuroimaging `.nii`/`.nii.gz`
volumes plus `.dtseries.nii` CIFTI dense time series (via the `nifti` extra —
nibabel). NIfTI loads as a 4-D voxel recording `(X, Y, Z, T)` carrying the
scanner affine and TR in metadata; CIFTI dense series load transposed to
`(n_grayordinates, T)` with the brain-structure breakdown recorded. Voxel
recordings can be parcellated into ROI series with
`obrian.data.parcellate.parcellate_recording(rec, scheme)` (or
`obrian run --parcellate <scheme>`, `parcellate` extra — nilearn fetches the
atlas once) using the fetchable Schaefer-2018 schemes `schaefer100` (BrainMass/
BrainGFM), `schaefer400` (CortexMAE/BrainHarmony) and `schaefer1000`. Schemes
that volumetric relabelling cannot honestly produce (BrainLM's unpublished A424
label map, the Schaefer+Tian 450-ROI fusion, Gordon-333 surface parcels) are
rejected with an explanation. `.gii`/`.mgz`/`.dscalar.nii` remain
recognised-but-rejected with a clear message.

### BrainResult — typed results out

`handle.encode()` returns a `BrainResult` — a typed, `Mapping`-compatible view
over the canonical result dict, so `result["output"]` keeps working:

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

`save()` moves torch tensors to CPU and writes atomically. `.obrian` is a
versioned zip (`result.json` + `arrays.npz`) preserving arrays, metadata and
provenance — no pickle. `.npz` is the lossy array-only export. Tensors on GPU
are handled; there is no unsafe deserialisation anywhere.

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

Execution is **sequential** — recordings may differ in channels, rate and
duration; nothing is stacked. Each result keeps its own provenance.

### BrainDataset — recording collections

Lazy collection — entries hold paths + sidecar metadata, recordings load on
access:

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

**Sidecars**: `<file>.json` may carry `subject`, `session`, `labels`, `metadata`
plus the channel keys the NumPy loader understands (`sampling_rate`, `modality`,
`units`, `channel_names`, `channel_units`). Subject and session are _never_
inferred from filenames. Deterministic ordering: directory scans are sorted;
`from_files` preserves list order. `from_bids` maps BIDS entities onto entries
via `mne_bids.find_matching_paths`. `ds.save_manifest("ds.json")` /
`BrainDataset.from_manifest(...)` round-trips entry metadata (paths + sidecar
fields, never signal data). Unsupported neuroimaging files (`.gii`, `.mgz`,
`.dscalar.nii`) are reported in `metadata["skipped"]`, not silently ignored;
NIfTI volumes and CIFTI dense series are scanned as fMRI entries.

### BrainPipeline — one call, file → result

```python
pipe = BrainPipeline(runtime, model="biot-six-datasets", device="auto", output_dir="./outputs")

result = pipe.run("subject01.edf")  # or a BrainRecording
batch = pipe.run(dataset)  # → BatchResult, per-rec .npz+provenance
```

`run()` also accepts per-call overrides (`model=`, `device=`, `modality=`,
`output_dir=`, `retain_results=`, `**params`). Dataset runs stream recordings
(never preload the whole set), use `continue_on_error=True`, and stream
`<id>.npz` + `<id>.provenance.json` per recording to `output_dir` as each
finishes. No preprocessing is added — the pipeline only orchestrates load →
encode → optional export.

### BrainComparator — compare facts, not similarity

```python
comp = BrainComparator(runtime)
cmp = comp.run(["biot-six-datasets", "eegpt", "labram"], recording)

cmp.summary()  # per-model: status, shape, dtype, duration, device, compatibility, error
cmp.results  # list[ModelRun]
cmp.to_dict() / cmp.save("./comparison/")  # comparison.json + per-model npz/provenance
```

Each model runs in its own `with runtime.load(...)` block — unloaded after use,
failures isolated per model. Missing models/dependencies are reported as
`status="error"` rows, not crashes. The comparison records shapes, dtypes,
timing, device, checkpoint revisions and verification status — **never**
cross-model similarity (outputs are not assumed comparable).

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

- Compatibility is checked **before** loading: `incompatible` → skipped,
  `requires_preprocessing` → skipped with the needed transform named, `unknown`
  → runs with a warning (`strict_compatibility=True` skips those too).
- Load time, warm-up and measured latency are separate; warm-up never enters the
  stats. Memory is a process-RSS delta labelled with its method — never a
  per-model allocation claim, never invented GPU numbers.
- One model's failure doesn't erase the others; `continue_on_error=False` aborts
  the run instead. `benchmark.cancel()` stops between models/runs.
- Runnable notebooks: `examples/benchmark/compare_eeg_models.ipynb`,
  `compare_meg_models.ipynb`. Full docs: `docs/benchmark-lab.md`.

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

- Every response is status-checked: HTTP errors raise `RemoteAPIError` (with
  `status_code` + `request_id`), connection failures raise
  `RemoteConnectionError`, malformed bodies raise `RemoteAPIError` too.
- `encode` takes a **server-local path** — files are not uploaded.
- `X-Request-ID` is sent on every request; `api_key` maps to
  `Authorization: Bearer` (or the server's `X-API-Key`).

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

All exceptions derive from `obrian.core.exceptions.OpenBrainError` and are
importable from there.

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

| method | path                              | notes                                                                                                               |
| ------ | --------------------------------- | ------------------------------------------------------------------------------------------------------------------- |
| `GET`  | `/api/version` `/api/health`      | version; health + loaded models (`/health` is auth-exempt)                                                          |
| `GET`  | `/api/models` `/api/models/{id}`  | registry / manifest metadata                                                                                        |
| `POST` | `/api/models/{id}/load` `/unload` | `{"params": {"device": "auto"}}`                                                                                    |
| `POST` | `/api/encode`                     | `{model, input:{path}, modality?, device?, params?}` → metadata + output shape/dtype (raw tensors stay server-side) |

Security: non-loopback binds refused without `--allow-remote`;
`--api-key`/`OBRIAN_API_KEY` enforces Bearer or `X-API-Key` auth; `--input-dir`
allowlists recording paths (symlink-resolved, traversal rejected, default cwd);
request bodies capped at 10 MB while streaming.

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

- `OBRIAN_HOME` (legacy `OPEN_BRAIN_HOME`) overrides the root; if `~/.obrian`
  doesn't exist but `~/.open-brain` does, the legacy dir is reused
  automatically.
- Pulls are transactional: download to temp dir → verify → rename; a failed pull
  leaves nothing installed.
- Every artifact records requested + resolved upstream revision and SHA-256
  fingerprints; manifests pin HF commit SHAs.

---

## Models

| No.       | Model                            | Family        | Subfamily     | EEG                                           | MEG       | iEEG      | fMRI      | fNIRS     | Capabilities | Notes                                                                                                                                     |
| --------- | -------------------------------- | ------------- | ------------- | --------------------------------------------- | --------- | --------- | --------- | --------- | ------------ | ----------------------------------------------------------------------------------------------------------------------------------------- |
| 1         | `axon`                           | braindecode   | -             | Supported                                     | -         | -         | -         | -         | encode       | AXON axis-factorized EEG FM; fixed 19-ch 10-20, 200 Hz, 10 s, internal z-score — needs `braindecode` extra                                |
| 2         | `barista-coords`                 | braindecode   | barista       | -                                             | -         | Supported | -         | -         | encode       | BaRISTA coords iEEG FM; any montage via MNE electrode positions, 2048 Hz, 3 s; USC non-commercial weights                                 |
| 3         | `biot-prest`                     | braindecode   | biot          | Supported                                     | -         | -         | -         | -         | encode       | BIOT variant; 16 ch, 200 Hz, 5 s windows                                                                                                  |
| 4         | `biot-shhs`                      | braindecode   | biot          | Supported                                     | -         | -         | -         | -         | encode       | BIOT variant; 18 ch, 200 Hz, 5 s windows                                                                                                  |
| 5         | `biot-six-datasets`              | braindecode   | biot          | Supported                                     | -         | -         | -         | -         | encode       | braindecode port; 18ch @200 Hz, 5 s windows                                                                                               |
| 6         | `brainomni-base`                 | braindecode   | brainomni     | Supported                                     | -         | -         | -         | -         | encode       | MIT; 256 Hz, 19-ch default montage; upstream publishes MEG too, but the v0.1 adapter implements EEG only                                  |
| 7         | `brainomni-tiny`                 | braindecode   | brainomni     | Supported                                     | -         | -         | -         | -         | encode       | BrainOmni compact variant; 256 Hz, 2 s, needs positions                                                                                   |
| 8         | `corteg-small`                   | braindecode   | corteg        | -                                             | -         | Supported | -         | -         | encode       | CORTEG-Small; 8 ch, 128 Hz, 1 s, positions from locs                                                                                      |
| 9         | `corteg-stanford-pooled`         | braindecode   | corteg        | -                                             | -         | Supported | -         | -         | encode       | CORTEG Stanford pooled; same contract                                                                                                     |
| 10        | `diver-01s-tiny`                 | braindecode   | diver1        | -                                             | -         | Supported | -         | -         | encode       | DIVER-1 0.1s Tiny; any montage, 500 Hz, 1 s                                                                                               |
| 11        | `diver-1s-small`                 | braindecode   | diver1        | -                                             | -         | Supported | -         | -         | encode       | DIVER-1 1s Small; any montage, 500 Hz, 2 s                                                                                                |
| 12        | `eegdino-medium`                 | braindecode   | eegdino       | Supported                                     | -         | -         | -         | -         | encode       | braindecode port; 19ch @200 Hz, 5 s windows, medium                                                                                       |
| 13        | `eegdino-small`                  | braindecode   | eegdino       | Supported                                     | -         | -         | -         | -         | encode       | braindecode port; 19ch @200 Hz, 5 s windows, small                                                                                        |
| 14        | `geonirs-base`                   | braindecode   | geonirs       | -                                             | -         | -         | -         | Supported | encode       | fNIRS foundation model; any HbO/HbR pairs, 5 Hz, 30 s                                                                                     |
| 15        | `geonirs-large`                  | braindecode   | geonirs       | -                                             | -         | -         | -         | Supported | encode       | GeoNIRS-Large; any HbO/HbR pairs, 5 Hz, 30 s, geometry from locs                                                                          |
| 16        | `mvpformer-m-pretrained`         | braindecode   | mvpformer     | -                                             | -         | Supported | -         | -         | encode       | MVPFormer-M (2048-d, 24 layers); same contract                                                                                            |
| 17        | `mvpformer-m-swec`               | braindecode   | mvpformer     | -                                             | -         | Supported | -         | -         | encode       | MVPFormer-M SWEC variant; same contract                                                                                                   |
| 18        | `mvpformer-s`                    | braindecode   | mvpformer     | -                                             | -         | Supported | -         | -         | encode       | SWEC-pretrained, 32 ch, 512 Hz, 20 s                                                                                                      |
| 19        | `mvpformer-s-fnusa`              | braindecode   | mvpformer     | -                                             | -         | Supported | -         | -         | encode       | MVPFormer-S FNUSE variant; same contract                                                                                                  |
| 20        | `mvpformer-s-mayo`               | braindecode   | mvpformer     | -                                             | -         | Supported | -         | -         | encode       | MVPFormer-S MAYO variant; same contract                                                                                                   |
| 21        | `mvpformer-s-swec`               | braindecode   | mvpformer     | -                                             | -         | Supported | -         | -         | encode       | MVPFormer-S SWEC variant; 32 ch, 512 Hz, 20 s                                                                                             |
| 22        | `samba-100s`                     | braindecode   | samba         | Supported                                     | -         | -         | -         | -         | encode       | SAMBA-100s, 94-ch montage, 128 Hz, 100 s                                                                                                  |
| 23        | `samba-2s`                       | braindecode   | samba         | Supported                                     | -         | -         | -         | -         | encode       | SAMBA-2s, 94-ch montage, 128 Hz, 2 s                                                                                                      |
| 24        | `signal-jepa`                    | braindecode   | signaljepa    | Supported                                     | -         | -         | -         | -         | encode       | 62-ch pretrain-aligned montage, 128 Hz, 2 s                                                                                               |
| 25        | `signal-jepa-without-chans`      | braindecode   | signaljepa    | Supported                                     | -         | -         | -         | -         | encode       | channel-agnostic, fixed 19-ch montage, 128 Hz, 2 s                                                                                        |
| 26        | `signaljepa-contextual`          | braindecode   | signaljepa    | Supported                                     | -         | -         | -         | -         | encode       | Signal-JEPA Contextual; fixed 19-ch, 128 Hz, 2 s                                                                                          |
| 27        | `signaljepa-postlocal`           | braindecode   | signaljepa    | Supported                                     | -         | -         | -         | -         | encode       | Signal-JEPA PostLocal; any channels, 128 Hz, 2 s                                                                                          |
| 28        | `signaljepa-prelocal`            | braindecode   | signaljepa    | Supported                                     | -         | -         | -         | -         | encode       | Signal-JEPA PreLocal variant                                                                                                              |
| 29        | `signaljepa-pretrained`          | braindecode   | signaljepa    | Supported                                     | -         | -         | -         | -         | encode       | 19-ch montage, 128 Hz, 2 s                                                                                                                |
| 30        | `steegformer-base`               | braindecode   | steegformer   | Supported                                     | -         | -         | -         | -         | encode       | 85M variant                                                                                                                               |
| 31        | `steegformer-large`              | braindecode   | steegformer   | Supported                                     | -         | -         | -         | -         | encode       | 302M variant                                                                                                                              |
| 32        | `steegformer-largev2`            | braindecode   | steegformer   | Supported                                     | -         | -         | -         | -         | encode       | 302M, 256-slot vocab                                                                                                                      |
| 33        | `steegformer-small`              | braindecode   | steegformer   | Supported                                     | -         | -         | -         | -         | encode       | MAE transformer; any channels, 128 Hz, ~7.8 s                                                                                             |
| 34        | `bbl`                            | braindecode   | -             | -                                             | Supported | -         | -         | -         | encode       | BBL MEG backbone, 306-ch Elekta FIF order, 250 Hz, 0.5 s                                                                                  |
| 35        | `bendr`                          | braindecode   | -             | Supported                                     | -         | -         | -         | -         | encode       | braindecode port; 20ch @250 Hz, 4 s windows                                                                                               |
| 36        | `brainbert`                      | braindecode   | -             | -                                             | -         | Supported | -         | -         | encode       | braindecode port; 2048 Hz, 1 s windows, any channel count                                                                                 |
| 37        | `braintokenizer`                 | braindecode   | -             | Supported                                     | -         | -         | -         | -         | encode       | BrainOmni stage-1 VQ tokenizer, 19 ch, 256 Hz, 2 s                                                                                        |
| 38        | `brant`                          | braindecode   | -             | -                                             | -         | Supported | -         | -         | encode       | braindecode port; 16ch @250 Hz, 90 s windows, ~508M params                                                                                |
| 39        | `cbramod`                        | braindecode   | -             | Supported                                     | -         | -         | -         | -         | encode       | braindecode port; 19ch @200 Hz, 30 s windows                                                                                              |
| 40        | `codebrain`                      | braindecode   | -             | Supported                                     | -         | -         | -         | -         | encode       | braindecode port; 19ch @200 Hz, 30 s windows                                                                                              |
| 41        | `duin`                           | braindecode   | -             | -                                             | -         | Supported | -         | -         | encode       | sEEG speech, 10 ch, 1000 Hz, 3 s                                                                                                          |
| 42        | `eegpt`                          | braindecode   | -             | Supported                                     | -         | -         | -         | -         | encode       | braindecode port; 62-ch fixed montage, 256 Hz, 4 s windows                                                                                |
| 43        | `epint`                          | braindecode   | -             | Supported                                     | -         | -         | -         | -         | encode       | braindecode port; channel-independent, 256 Hz, 12 s windows                                                                               |
| 44        | `jungmae`                        | braindecode   | -             | -                                             | -         | -         | -         | Supported | encode       | fNIRS MAE; 40 ch (20 HbO/HbR pairs), 5 Hz, 12 s                                                                                           |
| 45        | `labram`                         | braindecode   | -             | Supported                                     | -         | -         | -         | -         | encode       | braindecode port; 200 Hz, channel-name matching, 1 s patches                                                                              |
| 46        | `labram-braindecode`             | braindecode   | labram        | Supported                                     | -         | -         | -         | -         | encode       | LaBraM braindecode-converted weights; 200 Hz, channel-name matching, 1 s patches                                                          |
| 47        | `mapa`                           | braindecode   | -             | -                                             | -         | Supported | -         | -         | encode       | Brain Treebank, 4 ch, 2048 Hz, 1 s                                                                                                        |
| 48        | `megxl`                          | braindecode   | -             | -                                             | Supported | -         | -         | -         | encode       | 306-ch Neuromag, 50 Hz, 150 s                                                                                                             |
| 49        | `mirepnet`                       | braindecode   | -             | Supported                                     | -         | -         | -         | -         | encode       | braindecode port; 45-ch montage, 250 Hz, 4 s, 8-30 Hz band-pass                                                                           |
| 50        | `mtrenirs`                       | braindecode   | -             | -                                             | -         | -         | -         | Supported | encode       | MtReNIRS; any HbO/HbR pairs, 10 Hz, 10 s, coords+chromophore from locs                                                                    |
| 51        | `neurorvq`                       | braindecode   | -             | Supported                                     | -         | -         | -         | -         | encode       | braindecode port; 19ch @200 Hz, 4 s windows; CC BY-NC weights                                                                             |
| 52        | `pratibha2`                      | braindecode   | -             | Supported                                     | -         | -         | -         | -         | encode       | 19-ch montage, 200 Hz, 5 s                                                                                                                |
| 53        | `sleepfm`                        | braindecode   | -             | Supported                                     | -         | -         | -         | -         | encode       | PSG foundation model (EEG path); 128 Hz, 30 s                                                                                             |
| 54        | `sleepfmstager`                  | braindecode   | -             | Supported                                     | -         | -         | -         | -         | encode       | SleepFM + staging head, 4 ch, 30 s                                                                                                        |
| 55        | `tfm-tokenizer`                  | braindecode   | tfm_tokenizer | Supported                                     | -         | -         | -         | -         | encode       | TFM-Tokenizer VQ-VAE motif tokenizer; any ch, 200 Hz, 10 s — needs `tfm-tokenizer` extra                                                  |
| 56        | `zuna`                           | braindecode   | -             | Supported                                     | -         | -         | -         | -         | encode       | ZUNA1.1; fixed 19-ch, 256 Hz, 1.5 s                                                                                                       |
| 57        | `brainof`                        | brainof       | -             | Supported                                     | Supported | -         | Supported | -         | encode       | Brain-OF (NeurIPS 2026); any channel count, 256-d embeddings; needs `brainof` extra; only EEG verified — meg/fmri untested                |
| 58        | `brainof-large`                  | brainof       | -             | Supported                                     | Supported | -         | Supported | -         | encode       | Brain-OF Large 331M; any channel count -> 512-d — needs `brainof` extra                                                                   |
| 59        | `eeg-vjepa-vit-b`                | eegvjepa      | -             | Supported                                     | -         | -         | -         | -         | encode       | EEG-VJEPA ViT-Base; 19-ch 10-20, 1-40 Hz, 5-s frames x16 @100 Hz — needs `eeg-vjepa` extra                                                |
| 60        | `eeg-vjepa-vit-m`                | eegvjepa      | -             | Supported                                     | -         | -         | -         | -         | encode       | EEG-VJEPA ViT-Medium; 19-ch 10-20, 1-40 Hz, 5-s frames x32 @100 Hz — needs `eeg-vjepa` extra                                              |
| 61        | `universal-brain-base`           | facebook      | -             | Supported                                     | Supported | Supported | Supported | Supported | encode       | Meta encoder; needs `universal-brain` extra; only EEG inference verified — meg/ieeg/fnirs/fmri declared but untested                      |
| 62        | `universal-brain-small`          | facebook      | -             | Supported                                     | Supported | Supported | Supported | Supported | encode       | Universal Brain Small; same upstream pipeline as base                                                                                     |
| 63        | `universal-brain-tiny`           | facebook      | -             | Supported                                     | Supported | Supported | Supported | Supported | encode       | Universal Brain Tiny; same upstream pipeline as base                                                                                      |
| 64        | `universal-brain-xtiny`          | facebook      | -             | Supported                                     | Supported | Supported | Supported | Supported | encode       | Universal Brain XTiny; same upstream pipeline as base                                                                                     |
| 65        | `fbert-1m`                       | fbert         | -             | -                                             | -         | -         | Supported | -         | encode       | F-BERT-1M; 450-ROI fMRI series -> 128-d embedding (clean-room reimpl) — needs `fbert` extra                                               |
| 66        | `fbert-8m`                       | fbert         | -             | -                                             | -         | -         | Supported | -         | encode       | F-BERT-8M; 450-ROI fMRI series -> 384-d embedding (clean-room reimpl) — needs `fbert` extra                                               |
| 67        | `luna`                           | luna          | -             | Supported                                     | -         | -         | -         | -         | encode       | topology-agnostic latent queries, linear in channels; 256 Hz; CC BY-ND weights                                                            |
| 68        | `luna-huge`                      | luna          | -             | Supported                                     | -         | -         | -         | -         | encode       | LUNA-Huge ~311M; topology-agnostic EEG -> fixed latent — needs `braindecode` extra                                                        |
| 69        | `luna-large`                     | luna          | -             | Supported                                     | -         | -         | -         | -         | encode       | LUNA-Large ~43M; topology-agnostic EEG -> fixed latent — needs `braindecode` extra                                                        |
| 70        | `pratibha-1-medium`              | manas1        | -             | Supported                                     | -         | -         | -         | -         | encode       | MANAS-1 medium (Pratibha-1 400M); 32-layer, any ch, 200 Hz, position table — needs `manas1` extra                                         |
| 71        | `pratibha-1-small`               | manas1        | -             | Supported                                     | -         | -         | -         | -         | encode       | MANAS-1 small (Pratibha-1 40M); 12-layer, any ch, 200 Hz — needs `manas1` extra                                                           |
| 72        | `neuralace-codec`                | neuralace-eeg | -             | Supported                                     | -         | -         | -         | -         | encode       | Neuralace SEANet+RVQ codec; 41-site EEG -> codes + 256-d latent @30 fps — needs `neuralace-eeg` extra                                     |
| 73        | `neuralace-eeg`                  | neuralace-eeg | -             | Supported                                     | -         | -         | -         | -         | encode       | Neuralace EEG Encoder; any montage -> 41 sites, upstream extractor to 120 Hz — needs `neuralace-eeg` extra                                |
| 74        | `neuralace-eeg-raw`              | neuralace-eeg | -             | Supported                                     | -         | -         | -         | -         | encode       | Neuralace encoder raw-patch variant; any montage -> 41 sites -> 768-d @30 fps — needs `neuralace-eeg` extra                               |
| 75        | `neurolm-b`                      | neurolm       | -             | Supported                                     | -         | -         | -         | -         | encode       | NeuroLM-B neural tokenizer; 1-s channel segments @200 Hz -> 768-d tokens — needs `neurolm` extra                                          |
| 76        | `neurolm-l`                      | neurolm       | -             | Supported                                     | -         | -         | -         | -         | encode       | NeuroLM-L neural tokenizer (same 768-d tokenizer) — needs `neurolm` extra                                                                 |
| 77        | `neurolm-xl`                     | neurolm       | -             | Supported                                     | -         | -         | -         | -         | encode       | NeuroLM-XL neural tokenizer (1.7B LM checkpoint) — needs `neurolm` extra                                                                  |
| 78        | `physiowave-t`                   | physiowave    | -             | Supported                                     | -         | -         | -         | -         | encode       | PhysioWave-T EEG C1 encoder; 19-slot 10-20 montage, 256 Hz, 4 s windows — needs `physiowave-t` extra                                      |
| 79        | `brain-jepa`                     | -             | -             | -                                             | -         | -         | Supported | -         | encode       | Brain-JEPA ViT-B; 450-ROI fMRI `.npy` -> 768-d + 4500 tokens                                                                              |
| 80        | `braindit`                       | -             | -             | -                                             | -         | -         | Supported | -         | encode       | BrainDiT Stage-3 feature extraction; 424-ROI AA424 `.npy`, 40-TR clips                                                                    |
| 81        | `braingfm`                       | -             | -             | -                                             | -         | -         | Supported | -         | encode       | BrainGFM (ICLR 2026); Schaefer-100 FC `(100, 100)` `.npy` — caller supplies connectivity; needs `braingfm` extra                          |
| 82        | `brainlm`                        | -             | -             | -                                             | -         | -         | Supported | -         | encode       | ViT-MAE on A424 parcels as `(424, T)` `.npy`; needs `brainlm` extra                                                                       |
| 83        | `brainpro`                       | -             | -             | Supported                                     | -         | -         | -         | -         | encode       | BrainPro V1; EEG channel-set weights                                                                                                      |
| 84        | `brainsemantoks`                 | -             | -             | -                                             | -         | -         | Supported | -         | encode       | Brain-Semantoks; 457 ROIs (Schaefer-400 7n + Tian-3 + Buckner-7) `(457, T)` `.npy`, 100-TR crops, TR 2 s — needs `brainsemantoks` extra   |
| 85        | `cortexmae`                      | -             | -             | -                                             | -         | -         | Supported | -         | encode       | CortexMAE parcel variant; Schaefer-400 `(400, T)` `.npy` or NIfTI via `--parcellate schaefer400`; needs `cortexmae` extra                 |
| 86        | `cortexmae-a424`                 | -             | -             | -                                             | -         | -         | Supported | -         | encode       | CortexMAE A424 variant; 424-ROI parcellated `(424, T)` `.npy` — needs `cortexmae` extra                                                   |
| 87        | `cortexmae-schaefer1000`         | -             | -             | -                                             | -         | -         | Supported | -         | encode       | CortexMAE Schaefer-1000 variant; `(1000, T)` `.npy` — needs `cortexmae` extra                                                             |
| 88        | `cortexmae-schaefer400-seed2`    | -             | -             | -                                             | -         | -         | Supported | -         | encode       | CortexMAE Schaefer-400 seed-5402 run; `(400, T)` `.npy` — needs `cortexmae` extra                                                         |
| 89        | `eeg-x`                          | -             | -             | Supported                                     | -         | -         | -         | -         | encode       | EEG-X (Emotiv TUAB); EEG                                                                                                                  |
| 90        | `eeg-x-dreamer`                  | -             | -             | Supported                                     | -         | -         | -         | -         | encode       | EEG-X DREAMER task variant; 14-site EPOC montage                                                                                          |
| 91        | `eeg-x-stew`                     | -             | -             | Supported                                     | -         | -         | -         | -         | encode       | EEG-X STEW affective-state variant; 14-site EPOC montage                                                                                  |
| 92        | `eeg-x-tuev`                     | -             | -             | Supported                                     | -         | -         | -         | -         | encode       | EEG-X TUEV (TUH EEG events) variant; 19-site TUH montage                                                                                  |
| 93        | `eegmamba`                       | -             | -             | Supported                                     | -         | -         | -         | -         | encode       | EEGMamba; fixed 19-ch 10-20 (TUH order), 200 Hz, 30 s windows, 12 Mamba2 blocks — needs `eegmamba` extra                                  |
| 94        | `fmri-lm`                        | -             | -             | -                                             | -         | -         | Supported | -         | encode       | fMRI-LM stage-1 VQ tokenizer; 450 ROIs (Schaefer-400+Tian-S3) `(450, T)` `.npy`, 160-TR windows, TR 2 s — needs `fmri-lm` extra           |
| 95        | `labram-at-scale-atom-base`      | -             | -             | Supported                                     | -         | -         | -         | -         | encode       | LaBraM-at-Scale Atom-B; 200 Hz, 1 s patches, channel-name matching to 128-site 10-10 — needs `labram-at-scale` extra                      |
| 96        | `legend`                         | -             | -             | Supported                                     | -         | -         | -         | -         | encode       | LEGEND; channel-adaptive STFT + 8 Mamba2 blocks, 200 Hz, 0.1-70 Hz + notch — needs `legend` extra                                         |
| 97        | `mantis-8m`                      | -             | -             | Supported                                     | -         | -         | -         | -         | encode       | Mantis-8M general TS FM; univariate per-channel, 250 Hz, 512-sample windows — needs `mantis` extra                                        |
| 98        | `meggpt`                         | -             | -             | -                                             | Supported | -         | -         | -         | encode       | MEG-GPT; Glasser-52 source-space parcels @250 Hz, z-scored — needs `braindecode` extra                                                    |
| 99        | `mendr`                          | -             | -             | Supported                                     | -         | Supported | -         | -         | encode       | MENDR; any ch <=128 @200 Hz -> 192-d per 6-s epoch — needs `mendr` extra                                                                  |
| 100       | `neuro-gpt`                      | -             | -             | Supported                                     | -         | -         | -         | -         | encode       | Neuro-GPT Conformer encoder; 22-ch fixed montage, 2-s chunks @250 Hz — needs `neuro-gpt` extra                                            |
| 101       | `neurostorm`                     | -             | -             | -                                             | -         | -         | Supported | -         | encode       | NeuroSTORM 4-D Swin+Mamba MAE encoder; (96,96,96,T) volume `.npy`                                                                         |
| 102       | `omnifmri`                       | -             | -             | -                                             | -         | -         | Supported | -         | encode       | Omni-fMRI ViT-MAE encoder; (96,96,96,T) volume `.npy`                                                                                     |
| 103       | `panluna`                        | -             | -             | Supported                                     | -         | -         | -         | -         | encode       | PanLUNA 5.4M; electrode positions from channel names @256 Hz -> 256-d latents — needs `panluna` extra                                     |
| 104       | `popt`                           | -             | -             | -                                             | -         | Supported | -         | -         | encode       | PopT population model; BrainBERT per-electrode features -> CLS, iEEG only — needs `braindecode` extra                                     |
| 105       | `reve`                           | -             | -             | Supported                                     | -         | -         | -         | -         | encode       | 4-D electrode-position encoding, arbitrary montages; 200 Hz; REVE Responsible Use weights                                                 |
| 106       | `reve-large`                     | -             | -             | Supported                                     | -         | -         | -         | -         | encode       | REVE Large (depth 22, embed 1216); arbitrary montages, 200 Hz                                                                             |
| 107       | `reve-small`                     | -             | -             | Supported                                     | -         | -         | -         | -         | encode       | REVE Small (depth 4, embed 512); arbitrary montages, 200 Hz                                                                               |
| 108       | `singlem`                        | -             | -             | Supported                                     | -         | -         | -         | -         | encode       | SingLEM; per-channel independent, 128 Hz, <=16 s windows — needs `singlem` extra                                                          |
| 109       | `spera-eeg`                      | -             | -             | Supported                                     | -         | -         | -         | -         | encode       | SPERA-Base EEG foundation model; any montage via channel-name coords, 200 Hz, 1-s patches — needs `spera-eeg` extra                       |
| 110       | `spotr`                          | -             | -             | Supported                                     | -         | Supported | -         | -         | encode       | SPOTR-Base; <=128 ch @200 Hz -> 512-d CLS — needs `spotr` extra                                                                           |
| 111       | `leaf`                           | -             | -             | Supported                                     | -         | -         | -         | -         | encode       | LEAF dual-branch tower; fixed 65-ch template, 200 Hz, 10 s; non-commercial CBCR weights — needs `leaf` extra                              |
| 112       | `lingsante-pulse`                | -             | -             | Supported                                     | -         | -         | -         | -         | encode       | LingSante-Pulse; any montage, 128 Hz, 30 s windows — needs `lingsante-pulse` extra                                                        |
| 113       | `omni-eeg`                       | -             | -             | Supported                                     | -         | -         | -         | -         | encode       | OmniEEG-0.1 282M; any montage via Brain_Atlas, 200 Hz, 4 s; CC BY-NC weights — needs `omni-eeg` extra                                     |
| 114       | `eeg-fm-masking-mae-r9cm-l2`     | braindecode   | guetschel2026 | Supported                                     | -         | -         | -         | -         | encode       | Guetschel2026 MAE r9cm L2; fixed 19-ch montage, 200 Hz, 5 s — needs `braindecode` extra                                                   |
| 115       | `eeg-fm-masking-jepa-r9cm-l2`    | braindecode   | guetschel2026 | Supported                                     | -         | -         | -         | -         | encode       | Guetschel2026 JEPA r9cm L2; fixed 19-ch montage, 200 Hz, 5 s — needs `braindecode` extra                                                  |
| 116       | `eeg-fm-masking-mae-r6cm-l2`     | braindecode   | guetschel2026 | Supported                                     | -         | -         | -         | -         | encode       | Guetschel2026 MAE r6cm L2; fixed 19-ch montage, 200 Hz, 5 s — needs `braindecode` extra                                                   |
| 117       | `eeg-fm-masking-jepa-r6cm-l2`    | braindecode   | guetschel2026 | Supported                                     | -         | -         | -         | -         | encode       | Guetschel2026 JEPA r6cm L2; fixed 19-ch montage, 200 Hz, 5 s — needs `braindecode` extra                                                  |
| 118       | `eeg-fm-masking-mae-r12cm-l2`    | braindecode   | guetschel2026 | Supported                                     | -         | -         | -         | -         | encode       | Guetschel2026 MAE r12cm L2; fixed 19-ch montage, 200 Hz, 5 s — needs `braindecode` extra                                                  |
| 119       | `eeg-fm-masking-jepa-r12cm-l2`   | braindecode   | guetschel2026 | Supported                                     | -         | -         | -         | -         | encode       | Guetschel2026 JEPA r12cm L2; fixed 19-ch montage, 200 Hz, 5 s — needs `braindecode` extra                                                 |
| 120       | `eeg-fm-masking-mae-r9cm-l4`     | braindecode   | guetschel2026 | Supported                                     | -         | -         | -         | -         | encode       | Guetschel2026 MAE r9cm L4; fixed 19-ch montage, 200 Hz, 5 s — needs `braindecode` extra                                                   |
| 121       | `labram-at-scale-atom-large`     | -             | -             | Supported                                     | -         | -         | -         | -         | encode       | LaBraM-at-Scale Atom-L (400-d, 24 layers); scale_0.01 norm — needs `labram-at-scale` extra                                                |
| 122       | `labram-at-scale-atom-huge`      | -             | -             | Supported                                     | -         | -         | -         | -         | encode       | LaBraM-at-Scale Atom-H (800-d, 48 layers); scale_0.01 norm — needs `labram-at-scale` extra                                                |
| 123       | `labram-at-scale-molecule-base`  | -             | -             | Supported                                     | -         | -         | -         | -         | encode       | LaBraM-at-Scale Molecule-B (200-d, 12 layers); z-score clip-15 norm — needs `labram-at-scale` extra                                       |
| 124       | `labram-at-scale-molecule-large` | -             | -             | Supported                                     | -         | -         | -         | -         | encode       | LaBraM-at-Scale Molecule-L (400-d, 24 layers); z-score clip-15 norm — needs `labram-at-scale` extra                                       |
| 125       | `labram-at-scale-molecule-huge`  | -             | -             | Supported                                     | -         | -         | -         | -         | encode       | LaBraM-at-Scale Molecule-H (800-d, 48 layers); z-score clip-15 norm — needs `labram-at-scale` extra                                       |
| 126       | `labram-at-scale-quark-base`     | -             | -             | Supported                                     | -         | -         | -         | -         | encode       | LaBraM-at-Scale Quark-B (200-d, 12 layers); scale_0.01 norm — needs `labram-at-scale` extra                                               |
| 127       | `labram-at-scale-quark-large`    | -             | -             | Supported                                     | -         | -         | -         | -         | encode       | LaBraM-at-Scale Quark-L (400-d, 24 layers); scale_0.01 norm — needs `labram-at-scale` extra                                               |
| 128       | `labram-at-scale-quark-huge`     | -             | -             | Supported                                     | -         | -         | -         | -         | encode       | LaBraM-at-Scale Quark-H (800-d, 48 layers); scale_0.01 norm — needs `labram-at-scale` extra                                               |
| 129       | `labram-at-scale-quark-giant`    | -             | -             | Supported                                     | -         | -         | -         | -         | encode       | LaBraM-at-Scale Quark-G (1600-d, 64 layers, ~2B params — 8 GB checkpoint); scale_0.01 norm — needs `labram-at-scale` extra                |
| 130       | `hear-base`                      | -             | -             | Supported                                     | -         | -         | -         | -         | encode       | HEAR Base (6 layers); montage-agnostic via 3D coords, 200 Hz, 4 s — needs `hear` extra                                                    |
| 131       | `hear-large`                     | -             | -             | Supported                                     | -         | -         | -         | -         | encode       | HEAR Large (12 layers); montage-agnostic via 3D coords, 200 Hz, 4 s — needs `hear` extra                                                  |
| 132       | `brainmass`                      | -             | -             | -                                             | -         | -         | Supported | -         | encode       | BrainMass connectome encoder; Schaefer-100 series -> whole-scan Pearson FC -> 800-d — needs `brainmass` extra                             |
| 133       | `braincodes`                     | -             | -             | Supported                                     | -         | -         | -         | -         | encode       | BrainCodes (Microsoft); montage-agnostic via 3D-coord RoPE, 250 Hz, 10 s, median/MAD — needs `braincodes` extra                           |
| 134       | `brainsymphony`                  | -             | -             | -                                             | -         | -         | Supported | -         | encode       | BrainSymphony functional branch; 450-ROI series, 200-TP windows — needs `brainsymphony` extra                                             |
| 135       | `swift`                          | -             | -             | -                                             | -         | -         | Supported | -         | encode       | SwiFT 4D Swin transformer; 96^3x20-frame voxel clips — needs `swift` extra                                                                |
| 136       | `neuromamba-small`               | -             | -             | -                                             | -         | -         | Supported | -         | encode       | NeuroMamba-S (E128, 1.4M); 96^3x20-frame voxel clips, autoregressive Mamba2 — needs `neuromamba` extra                                    |
| 137       | `neuromamba-base`                | -             | -             | -                                             | -         | -         | Supported | -         | encode       | NeuroMamba-B (E192, 3.1M, paper main); 96^3x20-frame voxel clips — needs `neuromamba` extra                                               |
| 138       | `neuromamba-medium`              | -             | -             | -                                             | -         | -         | Supported | -         | encode       | NeuroMamba-M (E256, 5.4M); 96^3x20-frame voxel clips — needs `neuromamba` extra                                                           |
| 139       | `brainlm-650m`                   | -             | -             | -                                             | -         | -         | Supported | -         | encode       | BrainLM 650M (hidden 1280, 32 layers); A424 fMRI — needs `brainlm` extra                                                                  |
| 140       | `denolem`                        | -             | -             | Supported                                     | -         | -         | -         | -         | encode       | DenoLEM (101.3M); montage-agnostic EEG, any sfreq, non-commercial — needs `denolem` extra                                                 |
| 141       | `mind-eeg-tiny`                  | -             | -             | Supported                                     | -         | -         | -         | -         | encode       | MIND-EEG Tiny (17.8M, 384-d); montage-agnostic EEG, non-commercial weights — needs `mind-eeg` extra                                       |
| 142       | `mind-eeg-small`                 | -             | -             | Supported                                     | -         | -         | -         | -         | encode       | MIND-EEG Small (39.0M, 384-d) — needs `mind-eeg` extra                                                                                    |
| 143       | `mind-eeg-base`                  | -             | -             | Supported                                     | -         | -         | -         | -         | encode       | MIND-EEG Base (69.3M, 512-d) — needs `mind-eeg` extra                                                                                     |
| 144       | `mind-eeg-large`                 | -             | -             | Supported                                     | -         | -         | -         | -         | encode       | MIND-EEG Large (108.2M, 640-d) — needs `mind-eeg` extra                                                                                   |
| 145       | `mnemodyn-orion-333`             | -             | -             | -                                             | -         | -         | Supported | -         | encode       | MnemoDyn Orion-333 (197M); Gordon333+subcortical fMRI, 1200 TR — needs `mnemodyn` extra                                                   |
| 146       | `mnemodyn-orion-424`             | -             | -             | -                                             | -         | -         | Supported | -         | encode       | MnemoDyn Orion-424 (154M); 424-ROI fMRI — needs `mnemodyn` extra                                                                          |
| 147       | `mnemodyn-orion-450`             | -             | -             | -                                             | -         | -         | Supported | -         | encode       | MnemoDyn Orion-450 (154M); Schaefer-400+Tian-50 fMRI — needs `mnemodyn` extra                                                             |
| 148       | `mnemodyn-orion-450-ukbiobank`   | -             | -             | -                                             | -         | -         | Supported | -         | encode       | MnemoDyn Orion-450 UKB (148M); UK Biobank pretraining — needs `mnemodyn` extra                                                            |
| 149       | `eegdm`                          | -             | -             | Supported                                     | -         | -         | -         | -         | encode       | EEGDM (5.9M); channel-conditional diffusion backbone, auto bipolar TCP — needs `eegdm` extra                                              |
| 150       | `lead`                           | -             | -             | Supported                                     | -         | -         | -         | -         | encode       | LEAD (3.3M); Alzheimer's-detection EEG FM, any montage — needs `lead` extra                                                               |
| 151       | `brainharmony`                   | -             | -             | -                                             | -         | -         | Supported | -         | encode       | Brain-Harmony harmonix-f ViT-B (85M); Schaefer-400 fMRI `.npy` (T multiple of 48) -> 768-d + ROI-major tokens; needs `brainharmony` extra |
| 152       | `lumamba-lejepa-128`             | -             | -             | Supported                                     | -         | -         | -         | -         | encode       | LuMamba LeJEPA-128 (4.1M); LUNA + bidirectional Mamba EEG, montage-agnostic — needs `lumamba` extra                                       |
| 153       | `lumamba-lejepa-300`             | -             | -             | Supported                                     | -         | -         | -         | -         | encode       | LuMamba LeJEPA-300 (4.1M); 300-slice pretraining — needs `lumamba` extra                                                                  |
| 154       | `scerebro`                       | -             | -             | Supported                                     | -         | -         | -         | -         | encode       | S-CEReBrO (2.4M); windowed alternating-attention EEG MAE, any montage <=64 ch — needs `scerebro` extra                                    |
| 155       | `tablet`                         | -             | -             | -                                             | -         | -         | Supported | -         | encode       | TABLeT (129.5M); voxel fMRI via frozen DC-AE slice tokenizer + RoPE/GQA transformer — needs `tablet` extra                                |
| **Total** | **155 models**                   | -             | -             | EEG 105 · MEG 9 · iEEG 22 · fMRI 33 · fNIRS 8 | -         | -         | -         | -         | encode       | —                                                                                                                                         |

All braindecode models need the `braindecode` extra. EEG models accept
`--channels name1,name2,...` when the recording's channel count differs from the
checkpoint's. `reve`, `reve-small`, `reve-large`, `luna` and `barista-coords`
additionally need an MNE file — they read electrode positions from the header
(`.npy` input is rejected).

`obrian show <model>` prints each manifest's `verification` block — the
per-modality status vocabulary is `implemented` / `tested` /
`inference_verified` / `hardware_verified`.

## Verified

107 adapters have executed real-inference scripts under
`examples/models/single/` (verified on Apple Silicon MPS, run on cpu+cuda in CI
via `OBRIAN_DEVICE`) plus a cross-model comparison in
`examples/models/all.ipynb` and an SDK tour in `examples/models/sdk-tour.ipynb`.
Verification is **per modality**: each script runs one modality (`eeg` for most
models, `ieeg` for brainbert/brant/mvpformer-_/duin/mapa, `fmri` for brainlm,
`meg` for megxl/bbl, `fnirs` for jungmae/geonirs-base/geonirs-large/mtrenirs,
`ieeg` for corteg-_/diver-_, `eeg` for
signaljepa-contextual/postlocal/zuna/universal-brain-_). Other published
modalities are implemented and covered by weight-free tests but are not
inference-verified — Universal Brain EEG does not imply MEG/iEEG/fNIRS/fMRI;
Brain-OF EEG does not imply MEG/fMRI. BrainOmni publishes MEG upstream, but the
v0.1 adapter implements EEG only. CPU and CUDA device paths exist but are not
yet hardware-verified; per-modality status lives in each manifest's
`verification` section (`obrian show <model>`).

## Development

```bash
cd packages/libs/obrian
uv sync --frozen --extra dev --extra serve --extra sdk --extra hf
uv run pytest --cov=obrian --cov-fail-under=90   # unit + adapter-contract tests
uv run ruff check . && uv run ruff format .
```

See `AGENTS.md` (repo root and `packages/libs/obrian/`) for architecture,
conventions and the test-tier policy. Real-inference checks are the executed
`examples/models/` scripts and notebooks — the per-model `.py` scripts run on
cpu+cuda via the manual `workers.yaml` workflow.

## Status

155 model adapters covering EEG, MEG, iEEG, fMRI (parcellated ROI series and 4-D
volumes) and fNIRS, with structured preprocessing provenance, transactional
checkpoint installs, a local REST API and Python SDK. Real inference is verified
on Apple Silicon MPS for one modality per adapter; CPU and CUDA are supported
but not yet hardware-verified.

## License

MIT for the original runtime code. Model weights and some vendored model
components keep their own licences (e.g. Universal Brain weights are CC BY-NC
4.0 — non-commercial use only). LEAF (CBCR-1.0) and OmniEEG (CC BY-NC 4.0) are
also non-commercial; see `src/obrian/vendor/NOTICE`.
