# 02 — Features

User-visible behaviour, grouped by surface.

## CLI (`obrian`)

| Command               | Behaviour                                                                                                                                                                                                                                                                      |
| --------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `obrian version`      | Print `obrian <version>`                                                                                                                                                                                                                                                       |
| `obrian search [q]`   | Rich table (name, version, modalities, capabilities, status, licence) or `--json`; query matches id/name/description/modality                                                                                                                                                  |
| `obrian pull <id>`    | Download all manifest artifacts into `~/.obrian/models/<id>/checkpoints/`; writes `manifest.yaml`, `metadata.json` (incl. checkpoint SHA-256); refuses if already installed                                                                                                    |
| `obrian list`         | Installed models with size; `--json`                                                                                                                                                                                                                                           |
| `obrian show <id>`    | Manifest summary: version, provider, modalities, capabilities, status, licences, devices, installed flag                                                                                                                                                                       |
| `obrian inspect <id>` | Metadata-only: manifest, pull-time integrity, unloaded `get_info()`; never downloads weights, creates a runtime or loads a checkpoint. `--runtime` opts into loading + live diagnostics (always unloads). Structured adapter errors, `--json`                                  |
| `obrian run <id>`     | `-i/--input` recording (`.fif .edf .bdf .vhdr .snirf .nir .hdr .npy .npz`), `-m/--modality`, `-t/--task` (only `encode`), `-d/--device` (`cpu/mps/cuda[:N]/auto`), `-c/--channels` comma list, `-o/--output` `.npz`, `--metadata` JSON, `--json`. Unloads the model afterwards |
| `obrian ps`           | Models loaded by live processes only — state is pid-tagged, stale entries from crashed servers are hidden                                                                                                                                                                      |
| `obrian rm <id>`      | Delete install dir; prompts unless `-y/--yes`                                                                                                                                                                                                                                  |
| `obrian serve`        | `--host` (default `127.0.0.1`), `--port` (default `11435`), `--allow-remote` + mandatory `--api-key` for non-loopback binds (`--allow-insecure-remote` dev escape), `--input-dir` allowlist; needs `[serve]` extra                                                             |

Errors print `error: <msg>` to stderr and exit 1; usage errors exit 2 (typer
default). Every registry-facing command supports `--json`.

## REST API (`obrian serve`)

See [`06-api-specification.md`](06-api-specification.md) — `/api/version`,
`/api/health`, `/api/models`, `/api/models/{id}`, `/api/models/{id}/load`,
`/api/models/{id}/unload`, `/api/encode`. `OpenBrainError` → HTTP 400; missing
model → 404; bad request body → 422.

## Python SDK

- `BrainRuntime(config=None)` — in-process: `list_models()`, `get_model()`,
  `device_info()`, `load(id, device)`, `unload(id)`, `loaded_ids()`;
  `ModelHandle.encode(recording, **kwargs)` returns
  `{model, model_version, task, output, metadata, provenance}`.
- `BrainClient(base_url)` — httpx wrapper for the REST API; `encode()` returns
  metadata + output shape/dtype (raw tensors stay server-side).

## Model adapters

| id                     | Family       | Modalities                  | Notes                                      |
| ---------------------- | ------------ | --------------------------- | ------------------------------------------ |
| `universal-brain-base` | Meta UB base | eeg, meg, ieeg, fnirs, fmri | own adapter, needs `universal-brain` extra |
| `bendr`                | braindecode  | eeg                         | 20 ch, 250 Hz, 4 s windows, min-max scale  |
| `biot-six-datasets`    | braindecode  | eeg                         | 18 ch, 200 Hz, 5 s windows, p95 scale      |
| `brainbert`            | braindecode  | eeg                         | shared `BraindecodeEegAdapter` pipeline    |
| `brant`                | braindecode  | eeg                         | same pipeline                              |
| `cbramod`              | braindecode  | eeg                         | same pipeline                              |
| `labram`               | braindecode  | eeg                         | channel-name matching                      |
| `eegpt`                | braindecode  | eeg                         | 62-ch fixed montage, 256 Hz                |
| `codebrain`            | braindecode  | eeg                         | 19 ch, 200 Hz, 30 s windows                |
| `neurorvq`             | braindecode  | eeg                         | 19 ch, 200 Hz, 4 s windows                 |
| `eegdino-small`        | braindecode  | eeg                         | 19 ch, 200 Hz, 5 s windows                 |
| `eegdino-medium`       | braindecode  | eeg                         | same pipeline, medium checkpoint           |
| `epint`                | braindecode  | eeg                         | channel-independent, 256 Hz, 12 s          |

All adapters require the `braindecode` extra except `universal-brain`, which
needs its own extra. All manifests are `status: experimental`.

## OBrian Desktop (`obrian-desktop`, `packages/apps/cross/qt`)

Native PySide6/QML client of the same SDK — a GUI, never a second implementation
of the runtime.

| Area          | Behaviour                                                                                                                                                                                                                                                                                                                                                                                |
| ------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Overview      | Environment summary (installed models, library recordings, saved results, device), quick actions, activity feed, first-run onboarding                                                                                                                                                                                                                                                    |
| Models        | Searchable/filterable registry browser; detail view (capabilities, input contract, licence, source); install / load / unload / remove on background workers; per-recording compatibility verdict via `inspect_compatibility`                                                                                                                                                             |
| Recordings    | Library of recording pointers (`.npy/.npz/.fif/.edf/.bdf/.vhdr/.snirf/.nir/.hdr`) — files are never moved or modified. Search + modality/format/sfreq/channels/duration/status filters, 9 sort orders; import via picker (metadata probe + confirm), multi-select, drag & drop; detail view with Overview / Channels / Signal / Events & Annotations / Spatial / Metadata / Compare tabs |
| Signal viewer | Lazy windowed reads (≤32 channels, ~2400-point decimation, never whole-file loads): pan/zoom, per-channel toggles, z-normalise, file-event + annotation markers, "save window as derived `.npy`" with sidecar                                                                                                                                                                            |
| Annotations   | User markers (onset/duration/text) in `desktop/state.db` (SQLite), merged at display time with file-native events; JSON export; never written into source files                                                                                                                                                                                                                          |
| Operations    | Validate (`BrainRecording.findings()`), locate, export metadata/annotations JSON, relink moved files, remove from library, hand off to the experiment wizard                                                                                                                                                                                                                             |
| Experiments   | Guided wizard (recording → installed model → compatibility → device → output dir), background inference, `.obrian` result bundles, saved-results browser with provenance, export                                                                                                                                                                                                         |
| Datasets      | Dataset registry + scanner: BIDS conventions (`dataset_description.json`, `participants.tsv`, `sub-`/`ses-` entities) or plain inventories, modality counts, file tree; NIfTI volumes get an axial/coronal/sagittal slice viewer; signal files hand off to Recordings                                                                                                                    |
| Workbench     | Preprocessing pipeline editor over library recordings — ordered ops (crop, resample, select channels) with parameters, live output preview, background run, `<stem>_preprocessed.npy` + JSON sidecar export; pipelines persist per recording                                                                                                                                             |
| Benchmark     | Benchmark Lab — `obrian.benchmark.Benchmark` over a recording × installed-model set on a worker (cancellable), result summary, `.obrian` bundle save                                                                                                                                                                                                                                     |
| Studio        | Visualization Studio — pick a recording or `.obrian` result/benchmark bundle, render matplotlib figures (signal waveform, NIfTI slices, array, bundle diagnostics) to PNG                                                                                                                                                                                                                |
| Tasks         | Task Center — live status + persisted history of all background work (imports, pulls, loads, inference, benchmarks, preprocessing, exports)                                                                                                                                                                                                                                              |
| Settings      | Theme (`dark`/`light`/`system`), default device, output directory, about                                                                                                                                                                                                                                                                                                                 |

NIfTI/CIFTI/GIFTI/MGZ volumes can be browsed and slice-previewed in the Datasets
page, but remain outside model ingestion — they fail with an explicit reason
anywhere a `BrainRecording` is required, matching the SDK's ingestion boundary.
