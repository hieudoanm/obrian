# OBrian Desktop

OBrian Desktop — a native desktop application for discovering, installing,
inspecting and running pretrained brain models from the
[OBrian](https://github.com/hieudoanm/obrian) ecosystem. Built with **Python +
PySide6 (Qt 6 / QML)**.

The app is a GUI client of the `obrian` SDK — it does not reimplement the
runtime, registry, adapters, compatibility checks or result serialization.

## Install

```bash
cd packages/apps/cross/qt
uv sync --group dev          # or: pip install -e .
```

Requires Python ≥ 3.12. Model inference additionally needs the `obrian` extras
pulled in by this package's dependencies (`models`, `hf`, `bids`, `braindecode`,
`universal-brain`, `brainof`, `brainlm`).

## Launch

```bash
obrian-desktop               # installed entry point
python -m obrian_desktop     # equivalent
make dev                     # watch mode — restarts on .py changes
make run                     # single launch
```

## Features

- **Overview** — environment summary (installed models, library recordings,
  saved results, device), quick actions, recent activity, onboarding empty
  state.
- **Models** — searchable/filterable catalogue of all registry manifests
  (modality, install state), detail view with capabilities/input contract/
  source/license, install / load / unload / remove with background workers, and
  per-recording compatibility inspection via the SDK's `inspect_compatibility`.
- **Recordings** — a recording explorer over a persistent library (pointers only
  — source files are never moved or deleted):
  - Import `.npy/.npz/.fif/.edf/.bdf/.vhdr/.snirf/.nir/.hdr` via file picker,
    multi-select or drag & drop, with a metadata probe before registration;
    missing files can be relinked to their new location without losing
    annotations.
  - Library grid with search and filters (modality, format,
    sampling-rate/channel-count/duration buckets, status) plus nine sort orders;
    cached inspection metadata keeps filtering instant.
  - Detail view with Overview / Channels / Signal / Events & Annotations /
    Spatial / Metadata / Compare tabs: validation findings, per-channel table
    (type, unit, bad flag, position availability), a lazy windowed signal viewer
    (pan/zoom, per-channel toggles, z-normalise, event markers,
    save-window-as-derived-`.npy`), user annotations stored in app state (never
    in the source file) with JSON and BIDS `*_events.tsv` export, a 2-D
    sensor-layout view when the file carries electrode positions, full
    structured-metadata export, a BIDS-derivative dataset export for
    EEG/iEEG/MEG recordings (requires BIDS entities in the filename), and
    side-by-side metadata comparison.
- **Datasets** — dataset manager and BIDS explorer: register a dataset root,
  scan it for BIDS conventions (`dataset_description.json`, `participants.tsv`,
  `sub-`/`ses-`/`task-`/`run-` entities, events/channels/electrodes sidecars) or
  plain inventories. Scans run in the background with progress, cancellation,
  traversal bounds, change-detection caching in `state.db`, and on-demand
  rescan. Formal structural BIDS validation reports
  severity/path/field/explanation findings (valid / warnings / invalid /
  not-BIDS / unavailable — it is not the official BIDS Validator and never
  modifies data). NIfTI volumes get a lazy, orientation-aware slice viewer
  (axial/coronal/sagittal via the image affine, 4-D timepoints, intensity
  window, voxel/world coordinates); signal files can be handed to the Recordings
  library.
- **Workbench** — preprocessing pipeline editor over a library recording:
  ordered op cards (crop, resample, channel selection, band/high/low-pass and
  notch filters, average reference, bad-channel marking) with reorder,
  enable/disable and per-op parameters; named pipeline configs save/load/delete;
  per-step modality compatibility is checked before run; a live estimated-output
  preview; background execution on `ctx.tasks` with cooperative cancel; export
  to a collision-safe `<stem>_preprocessed.<ext>` (unique suffixes, never
  overwrites) written atomically (temp → rename, rollback on failure, header
  re-validation). Format is chosen by content: MNE-native EEG/iEEG sources
  (`.fif/.edf/.bdf/.vhdr/.snirf/.nir/.hdr`) export as real `.fif` via MNE; fNIRS
  recordings with full probe geometry export as `.snirf`; everything else gets
  `.npy` plus a JSON sidecar (`obrian.derivative/1`) carrying channel
  names/types/units/positions, sampling rate, bad channels, reference info,
  operations and provenance. A batch mode applies the same pipeline to a checked
  set of recordings under the standard batch contract (`core/batch.py`):
  per-item records (completed/failed/skipped/cancelled/not-started), honest
  `partially_succeeded`/`cancelled` summaries persisted for restart inspection,
  per-file compatibility and error isolation, each output registered as a
  derived recording. Each successful run registers the output as a derived
  recording linked to its source (`derived_from`) — originals are never
  modified.
- **Benchmark** — Benchmark Lab: pick one or more library recordings and a set
  of installed models, choose device/warmup/measured runs, and sweep
  `obrian.benchmark.Benchmark` over the matrix on a worker (with cancellation).
  Every run is persisted to `state.db` with the effective config, the resolved
  recording brief actually fed to each model
  (modality/sfreq/channels/duration/units/fingerprint — identical input for all
  models in a sweep) and per-model detail (compatibility, load time, latency
  mean/median/min–max/std, RSS delta, output shape/dtype, adapter preprocessing
  provenance). Results show a live summary grid, a run-history panel
  (view/delete), and a side-by-side comparison table across saved runs.
- **Studio** — Visualization Studio: pick any recording or `.obrian`
  result/benchmark bundle and render figures — signal waveforms with event
  markers, Welch PSD spectra, z-normalised channel overlays, PCA embedding
  scatters for 2-D model outputs, array summaries, and bundle diagnostics (NIfTI
  volumes stay in the Datasets viewer). MNE-backed recordings
  (`.fif/.edf/.bdf/.vhdr/.snirf/.nir/.hdr`) additionally get brain figures: a
  multi-latency **topomap** (scalp interpolation of the dominant positioned
  channel type, bad channels marked) and an **inflated cortical surface** with
  sensor positions overlaid via `mne.viz.Brain` — the latter needs the fsaverage
  template, fetched once via `mne.datasets.fetch_fsaverage()` (~200 MB to
  `~/mne_data`) and is skipped silently until cached. Signal files also get an
  interactive canvas viewer (decimated stacked traces, drag-pan, wheel-zoom,
  per-channel show/hide chips, event markers) above the figures, and "Compare
  with…" renders a second file's figures alongside (titles prefixed `B ·`).

  ![Studio topomap — six latencies across a 12 s EEG recording](docs/images/studio-topomap.png)
  ![Studio cortical surface — fsaverage inflated cortex](docs/images/studio-cortical-surface.png)

- **Projects** — research-project manager: group library recordings, datasets
  and saved benchmark runs into named projects with a description and free-text
  notes. Each workspace item carries its own note and resolves live against the
  library (missing sources are flagged, never silently dropped). Items open
  their owning page pre-selected, "→ Bench" / "→ Batch" hand the project's
  recordings to Benchmark Lab or batch Experiments pre-selected, and exports in
  two flavours: "Export manifest" writes `<name>.project.v2.json` (schema
  `obrian.project/2` — project metadata, typed resources with relationships,
  pipeline configs, benchmark snapshots, per-item notes and resolved paths) and
  "Archive" writes `<name>.obrian-project.zip` — the manifest plus `.obrian`
  result bundles and benchmark/pipeline snapshots with sha256 integrity entries
  (source recordings excluded unless requested). "Import" validates schema,
  paths and hashes, then recreates the project and its associations under fresh
  ids — nothing is overwritten.
- **Experiments** — guided inference dialog (recording → installed model →
  compatibility verdict → device → output dir), background execution with
  elapsed-time status, `.obrian` result bundles saved to the OBrian results
  directory, a saved-results browser with provenance, and export. Tick up to
  four result cards to compare them side-by-side (model, version, task,
  duration, output shape, device, recording) in a comparison panel. A batch
  panel runs one installed model over a checked set of recordings sequentially
  on a worker under the same batch contract as Workbench (per-item outcomes,
  honest partial/cancelled summaries persisted for restart) — the model is
  leased once via `core/model_lifecycle.py`, so a model the user loaded stays
  loaded after the batch and inference calls are serialised through the SDK's
  encode lock. Result bundles are allocated collision-free and written
  atomically.
- **Tasks** — Task Center: live status and persisted history of every background
  job (imports, pulls, loads, inference, benchmarks, preprocessing, exports)
  with progress, messages and cancellation. In-flight tasks are persisted at
  start so a crash/restart marks them `interrupted` rather than losing them;
  state mutations are lock-guarded for worker/GUI safety; on shutdown the pool
  cancels cooperatively with a bounded wait, and orphaned OBrian temp files are
  swept from managed output dirs on next start.
- **Settings** — dark/light theme, default device, output directory, About
  (versions, links).

All long-running work (checkpoint pulls, model loads, recording reads,
inference) runs on a `QThreadPool` — the UI stays responsive.

## Recording Explorer

The Recordings page is a full explorer, not just an importer:

- **Library** — persistent index of recording _pointers_ (absolute paths; source
  files are never moved, modified or deleted). Search plus
  modality/format/sampling-rate/channel-count/duration/status filters and nine
  sort orders; cached inspection metadata makes filtering instant.
- **Import** — single-file picker with a metadata probe + confirmation dialog,
  multi-select, and drag & drop anywhere on the page. Genuinely unsupported
  formats (GIFTI surfaces, FreeSurfer MGZ, CIFTI scalars) fail with an explicit
  reason.
- **Detail tabs** — Overview (metadata grid + validation findings), Channels
  (per-channel type/unit/bad/position table with viewer toggles), Signal (lazy
  windowed viewer: pan/zoom, ≤32 channels, column-decimated to ~2400 points,
  per-channel z-normalise, event markers, "save window as derived `.npy`"),
  Events & Annotations, Spatial (2-D sensor layout when position metadata
  exists), Metadata (structured sections + JSON export), Compare (side-by-side
  factual diff vs any other entry).
- **Annotations** — user markers (onset/duration/text) stored in app state,
  merged at display time with file-native events read live from the recording;
  never written back into the source file.
- **Operations** — validate via the SDK (`BrainRecording.findings()`), locate in
  file manager, export metadata/annotations JSON and BIDS events.tsv, relink a
  moved file (entry, annotations and history preserved, then re-inspected),
  remove from library, and hand off to the Experiments wizard.

## Application state

Desktop state lives in `<OBRIAN_HOME>/desktop/state.db` — a SQLite database with
ordered, append-only schema migrations (`core/store/db.py`; a legacy
`state.json` is imported once on first run). It holds:

- `recordings` — library entries: `id`, `name`, `path`, `modality`, cached
  inspection fields (`format`, `sfreq`, `n_channels`, `n_samples`, `duration_s`,
  `file_size`, `subject`, `session`, `task`, `checksum`),
  `status`/`status_detail`, `last_opened`, `derived_from`, and a `metadata` bag
  (`shape`, `dtype`, `units`, `has_positions`, `n_events`, `channel_types`,
  `workbench_ops`). Cached fields are refreshed on open/import/relink;
  `status: "missing"` is computed live from the filesystem, not stored.
- `annotations` — per-recording user markers
  `{entry_id, ann_id, onset_s, duration_s, text, created_at, updated_at}`.
- `datasets` — registered dataset roots `{id, name, root, kind, added_at}`
  (`kind` = `bids`/`plain`).
- `dataset_scans` — cached scan indexes per dataset
  `{dataset_id, scanned_at, fingerprint, payload}`; re-verified by a cheap
  filesystem fingerprint on selection and rescanned when the tree changes.
- `tasks` — persisted background-task history
  `{id, name, status, message, created, finished}`.
- `activity` — capped (50) audit log of imports, exports, annotations, relinks,
  removals.
- `settings` — key/value store: `theme` (`dark`/`light`/`system`),
  `default_device`, `output_dir`, `examples_seeded`.

File-native events/annotations are _not_ copied into state — they are read from
the recording on demand and merged with user annotations for display/export.

## Layout

```
src/obrian_desktop/
  app.py               # entry: QApplication, theme, context, page wiring
  __main__.py          # `python -m obrian_desktop`
  core/
    sdk.py             # DesktopSDK — SDK access boundary (lazy BrainRuntime)
    bundles.py         # obrian result/benchmark bundle loaders (used by DesktopSDK)
    inspect/           # metadata-only file inspection, windowed reads, events, positions
    state/ + store/    # DesktopState over SQLite (desktop/state.db, versioned migrations)
    tasks.py           # unified task system — status model, progress, cancellation, history
    workers.py         # QThreadPool TaskManager
    reader.py          # shared RecordingReader cache for loaded BrainRecording objects
    integrity.py       # file-existence/checksum verification for library entries
    preview.py         # bounded channel previews
    op_registry.py     # op specs: params, kinds, modality compatibility
    signal_ops.py      # array-level ops: SOS filters, referencing
    preprocess.py      # op dispatch, materialisation, preview, .npy export
    bids/              # dataset indexing: entities, sidecars, bounded
                       #   scanner, hierarchy, structural validator
    volume/            # lazy nibabel proxy (affine-aware slices, 4-D,
                       #   LRU cache) + PNG/stat rendering
    provenance.py      # derivation contract: source/method/params/
                       #   software versions embedded in sidecars
    viz/               # matplotlib figure engine for the Studio page
    project_export.py  # project manifest builder (obrian.project/1)
    context.py         # DesktopContext — dependency injection for pages
    examples.py        # synthetic example recordings seeded on first run
  controllers/         # QML-facing controllers — packages per page (recordings/,
                       #   models/, experiments/, datasets/, workbench/, bench/,
                       #   studio/, projects/) + single-file controllers
                       #   (tasks, overview, settings, app_controller, theme)
  theme/               # design tokens exposed to QML as `theme.*`
  qml/
    Main.qml           # window shell, navigation, dialogs
    components/        # themed primitives + per-page subdirs (recordings/,
                       #   models/, experiments/, datasets/, workbench/, bench/,
                       #   studio/, projects/, tasks/, settings/, shell/)
    pages/             # thin composition roots, one per page
  resources/           # app logo + icons
scripts/dev.py         # watch-and-restart dev launcher
```

## Tests

```bash
make test        # QT_QPA_PLATFORM=offscreen pytest
```

Tests use `pytest-qt` with an isolated `OBRIAN_HOME`; page tests exercise the
real registry/compatibility code paths without downloading weights.

## Reliability & scientific integrity

Hardening contracts that hold across the app:

- **No silent overwrites** — every file-producing workflow allocates through
  `core/outputs.py` (`allocate_path`/`allocate_pair`): human-readable stems plus
  deterministic `_v2`, `_v3`… suffixes. Atomic writes go to a hidden `.*.tmp`
  sibling in the destination filesystem and are `os.replace`d into place;
  failures roll back only files this call created.
- **Honest batch results** — `core/batch.py` defines the item contract
  (`completed`/`failed`/`skipped`/`cancelled`/`not_started`) and summary
  semantics (`succeeded`/`partially_succeeded`/`failed`/`cancelled`). Unstarted
  items are preserved on cancel; outcomes persist in `state.db` (`batch_runs`)
  for post-restart inspection.
- **BIDS derivatives** — Detail → "BIDS…" writes a BIDS dataset tree (eeg/ieeg
  `.edf`, meg `.fif`, channels/events/electrodes/coordsystem TSV+JSON sidecars)
  for recordings whose filename carries `sub-`/`ses-`/`task-`/`run-` entities.
- **Metadata preservation** — derivatives carry `obrian.derivative/1` sidecars
  (sampling rate, channel names/types/units/positions, bad channels, reference
  method + pool, operations, provenance with source path/format and op params).
  `.fif` export is used for MNE-native EEG-family sources and `.snirf` for fNIRS
  recordings with probe geometry; `.npy`+sidecar is the documented lightweight
  fallback (`format_limitations` is stated in every sidecar).
- **Memory awareness** — `core/memory.py` estimates array + filter work memory
  before runs (shown in the Workbench preview); NIfTI browsing uses slice-level
  proxy reads with a bounded LRU cache keyed by file identity + orientation +
  indices (stale entries invalidated on mtime/size change).
- **Model ownership** — `core/model_lifecycle.py` separates user pins from task
  leases over the SDK's refcounted handles: batches load a model once, never
  unload a model the user loaded, and concurrent inference serialises on the
  adapter's encode lock.
- **Preprocessing correctness** — average reference uses an explicit
  eligible-channel pool (EEG-type channels minus marked-bad minus auxiliary
  types, or a user-specified `ref_channels` set) and refuses MEG; marked-bad vs
  removed-from-derivative are distinct states reconciled after channel
  selection; `.npz` archives with multiple arrays require explicit selection
  (sidecar `"array"` key) instead of silently taking `files[0]`; every op
  declares a metadata-transform contract (`op_registry.META_CONTRACTS`).
- **Scientific validation** — `tests/test_scientific.py` compares band-pass
  output against MNE's `iir_sos` reference (interior agreement ~1e-3, edge
  difference documented as MNE's reflect-padding), notch attenuation, and exact
  average-reference pool math.

## Supported formats

| Format                                                            | Role                                                       | Status                                                                                  |
| ----------------------------------------------------------------- | ---------------------------------------------------------- | --------------------------------------------------------------------------------------- |
| `.npy` / `.npz`                                                   | signal recordings, derivatives                             | Fully supported; multi-array `.npz` needs an explicit `"array"` sidecar key             |
| `.fif` `.edf` `.bdf` `.vhdr` `.snirf` `.nir` `.hdr`               | MNE-native recordings + `.fif` derivatives                 | Supported (metadata preserved via MNE info/annotations + sidecar)                       |
| NIfTI `.nii`/`.nii.gz`                                            | volumetric browsing (3-D/4-D slices), fMRI model ingestion | Supported — metadata inspection, slice proxy browsing, ingestible via the `nifti` extra |
| `.obrian` bundles                                                 | inference results, benchmark payloads                      | Fully supported; atomic + collision-safe writes                                         |
| `obrian.project/2` manifest, `obrian.project-archive/1` zip       | project portability                                        | Supported; import validates schema, paths and sha256                                    |
| BIDS `events.tsv`, dataset scans                                  | export/discovery                                           | Supported (structural validator, not the official BIDS Validator)                       |
| CIFTI dense series `.dtseries.nii`                                | fMRI model ingestion                                       | Supported via the `nifti` extra — transposed to (grayordinates, time)                   |
| GIFTI/MGZ, CIFTI scalars `.dscalar.nii`, SNIRF-as-derivative, NWB | —                                                          | Unsupported                                                                             |

## Capability matrix & performance

- `docs/capability-matrix.md` — per-modality
  import/inspect/visualise/preprocess/export/inference statuses.
- `docs/perf-baseline.md` — measured workload timings and memory bounds;
  `tests/test_perf.py` enforces the bounds.
- Integration fixtures: `make test-integration` (real MNE/NIfTI/SNIRF files,
  sha256-verified, cached under `~/.cache/obrian-test-fixtures`);
  `make test-scientific` for the DSP validation suite.

## Known limitations

- Recordings library is a GUI-side pointer index (the SDK has no library
  concept); entries reference absolute paths.
- Inference is sequential (one experiment at a time) — concurrent model loads on
  shared devices are not assumed thread-safe.
- Signal viewer shows a bounded, column-decimated window (≤ 32 channels, ≤ ~2400
  points) for inspection — no filtering/ICA/source reconstruction; the spatial
  view is a 2-D head-coordinate projection and requires position metadata in the
  file or sidecar.
- The Workbench applies array-level ops only (crop, resample, channel selection,
  SOS-IIR filters, average reference, bad-channel marking) — no epoching, ICA,
  artefact rejection or source reconstruction; epoch extraction is not yet an
  op.
- Studio figures are matplotlib PNGs rendered on demand; the interactive signal
  canvas covers pan/zoom, per-channel show/hide toggles and event overlays but
  has no measurements or export — it is a viewer, not an editor.
- NIfTI volumes can be browsed and slice-previewed in Datasets, but remain
  outside model ingestion — they fail with an explicit reason anywhere a
  `BrainRecording` is required (CIFTI/GIFTI/MGZ likewise).
- Annotations, cached inspection metadata, datasets and task history live in
  `<obrian home>/desktop/state.db` (SQLite); file-native events/annotations are
  read live and merged at display time.
- No PyInstaller bundle yet; run from source or an environment.
- Model-specific extras are installed with the package; individual adapters may
  still report missing optional deps at load time — errors surface in the UI.
