# 04 — Architecture

All implementation lives in `packages/libs/obrian/src/obrian/` (Python ≥ 3.12,
src layout, hatchling wheel). `packages/landing` is a static Next.js site with
no runtime coupling.

## Module map

```text
obrian/
├── cli/main.py            # typer app: version/search/pull/list/show/inspect/ps/rm/run/serve/bench
├── core/
│   ├── config.py          # Config — everything under ~/.obrian (OBRIAN_HOME override)
│   ├── registry.py        # Registry — loads manifests/*.yaml (+ optional extra dirs)
│   ├── model_manager.py   # ModelManager — pull/list/rm, hashes, loaded-state file
│   ├── runtime.py         # BrainRuntime + ModelHandle — lazy load, encode, provenance
│   ├── downloader.py      # HF snapshot_download per artifact → checkpoints/<name>/
│   ├── device.py          # detect_device — CUDA > MPS > CPU, torch optional
│   ├── provenance.py      # collect_provenance — metadata-only execution record
│   ├── preprocessing.py   # PreprocessingRecord + window_stats()
│   ├── inspection.py      # `obrian inspect` — metadata-only model reports
│   ├── release.py         # release validation + `obrian version` plumbing
│   └── exceptions.py      # OpenBrainError hierarchy (typed errors)
├── data/
│   ├── recording.py       # BrainRecording pydantic model (opaque `data` payload)
│   ├── dataset.py         # BrainDataset — lazy entries, sidecars, filtering
│   └── formats/           # load_recording — .npy/.npz (numpy) and MNE formats; metadata only
├── models/
│   ├── manifest.py        # ModelManifest/Artifact/Requirements/LicenseInfo (pydantic)
│   ├── base.py            # BaseModelAdapter ABC — load/unload/validate_input/encode/get_info
│   ├── loader.py          # load_adapter — importlib from manifest.adapter.{module,class}
│   └── adapters/<name>/   # one dir per model family; shared helpers in _shared.py
├── pipeline.py            # BrainPipeline — file/recording/dataset → result
├── compare.py             # BrainComparator — factual multi-model comparison
├── benchmark/             # Benchmark Lab + leaderboard (tasks registry, probe, ranked JSON)
├── manifests/             # model yaml manifests (force-included)
├── api/app.py             # create_app() — FastAPI, OpenBrainError → 400
└── sdk/                   # BrainClient + AsyncBrainClient over shared _Endpoints ([sdk] extra)
```

## OBrian Desktop (`packages/apps/cross/qt`)

PySide6/QML shell over the same `obrian` package — installed editable via
`[tool.uv.sources]`.

```text
obrian_desktop/
├── app.py               # build_engine(ctx) — controllers → QML context props → Main.qml
├── core/
│   ├── sdk.py           # DesktopSDK — SDK access boundary (lazy BrainRuntime);
│   │                   #   bundle loaders live in bundles.py to keep this file small
│   ├── inspect/         # metadata-only file inspection, windowed reads, events, positions
│   ├── state/ + store/  # DesktopState over SQLite (<OBRIAN_HOME>/desktop/state.db,
│   │                   #   versioned migrations; legacy state.json auto-imported)
│   ├── tasks.py         # unified task system — status model, progress, cancellation, history
│   ├── workers.py       # QThreadPool TaskManager — all heavy work off the GUI thread
│   ├── reader.py        # shared RecordingReader cache for loaded BrainRecording objects
│   ├── integrity.py     # file-existence/checksum verification for library entries
│   ├── preprocess.py    # workbench op registry + .npy export
│   ├── bids.py          # BIDS/plain dataset scanner (no pybids)
│   ├── volume.py        # nibabel NIfTI probes + slice→PNG extraction
│   ├── viz.py           # matplotlib figure engine for the Studio page
│   ├── context.py       # DesktopContext — dependency injection
│   └── examples.py      # synthetic example recordings (first-run seed)
├── controllers/         # one QObject facade per page — packages for recordings/,
│                        #   models/, experiments/; single files for datasets,
│                        #   workbench, bench, studio, tasks, overview, settings
├── theme/               # design tokens exposed to QML as `theme.*`
└── qml/                 # Main.qml shell + components/ (primitives + per-page
                         #   subdirs) + pages/ (thin composition roots)
```

Design rules specific to the desktop app: the recordings library is a pointer
index (source files are never moved/modified); user annotations live in
`desktop/state.db`, never inside recordings; file inspection and windowed reads
are lazy and bounded; all file/model/inference work runs on `ctx.tasks` workers;
only `core/sdk.py` (and its `bundles.py` helper) imports `obrian`.

## Request flow (`obrian run` / `POST /api/encode`)

1. `load_recording(path)` → `BrainRecording` (format inferred from suffix;
   loaders extract metadata only — never resample/filter).
2. `BrainRuntime.load(id, device)` → manifest (installed-only) → `detect_device`
   → supported-device check → `load_adapter` → `adapter.load(device)` →
   `ModelHandle` cached in `_loaded` and marked in `runtime-state.json`.
3. `handle.encode(recording)` → capability check (`encode`) → modality check →
   `validate_recording` → `adapter.validate_input` → `adapter.encode` → result
   dict `{model, model_version, task, output, metadata, provenance}`.
4. REST wraps the same path; tensor payloads are described by shape/dtype, never
   serialized.

## Design rules (from PLAN.md, enforced in code)

- Model-native execution: adapters wrap upstream code (`universal_brain`
  package, `braindecode.models.*`); obrian never reimplements model math.
- Explicit compatibility: modality/device/channel validation raises typed
  errors; `--channels` is the only sanctioned channel selection.
- Provenance over payloads: record hashes/metadata, never recording contents.
- Optional deps stay optional: torch/mne/braindecode/hf behind extras; `Config`
  degrades to CPU-only without torch.
