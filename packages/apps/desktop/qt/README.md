# OBrian Desktop

OBrian Desktop — a native desktop application for discovering, installing, inspecting and running pretrained brain models from the [OBrian](https://github.com/hieudoanm/obrian) ecosystem. Built with **Python + PySide6 (Qt 6 / QML)**.

The app is a GUI client of the `obrian` SDK — it does not reimplement the runtime, registry, adapters, compatibility checks or result serialization.

## Install

```bash
cd packages/apps/desktop/qt
uv sync --group dev          # or: pip install -e .
```

Requires Python ≥ 3.12. Model inference additionally needs the `obrian` extras pulled in by this package's dependencies (`models`, `hf`, `bids`, `braindecode`, `universal-brain`, `brainof`, `brainlm`).

## Launch

```bash
obrian-desktop               # installed entry point
python -m obrian_desktop     # equivalent
make dev                     # watch mode — restarts on .py changes
make run                     # single launch
```

## Features

- **Overview** — environment summary (installed models, library recordings, saved results, device), quick actions, recent activity, onboarding empty state.
- **Models** — searchable/filterable catalogue of all registry manifests (modality, install state), detail view with capabilities/input contract/ source/license, install / load / unload / remove with background workers, and per-recording compatibility inspection via the SDK's `inspect_compatibility`.
- **Recordings** — a recording explorer over a persistent library (pointers only — source files are never moved or deleted):
  - Import `.npy/.npz/.fif/.edf/.bdf/.vhdr/.snirf/.nir/.hdr` via file picker, multi-select or drag & drop, with a metadata probe before registration; missing files can be relinked to their new location without losing annotations.
  - Library grid with search and filters (modality, format, sampling-rate/channel-count/duration buckets, status) plus nine sort orders; cached inspection metadata keeps filtering instant.
  - Detail view with Overview / Channels / Signal / Events & Annotations / Spatial / Metadata / Compare tabs: validation findings, per-channel table (type, unit, bad flag, position availability), a lazy windowed signal viewer (pan/zoom, per-channel toggles, z-normalise, event markers, save-window-as-derived-`.npy`), user annotations stored in app state (never in the source file) with JSON and BIDS `*_events.tsv` export, a 2-D sensor-layout view when the file carries electrode positions, full structured-metadata export, and side-by-side metadata comparison.
- **Datasets** — dataset manager and BIDS explorer: register a dataset root, scan it for BIDS conventions (`dataset_description.json`, `participants.tsv`, `sub-`/`ses-`/`task-`/`run-` entities, events/channels/electrodes sidecars) or plain inventories. Scans run in the background with progress, cancellation, traversal bounds, change-detection caching in `state.db`, and on-demand rescan. Formal structural BIDS validation reports severity/path/field/explanation findings (valid / warnings / invalid / not-BIDS / unavailable — it is not the official BIDS Validator and never modifies data). NIfTI volumes get a lazy, orientation-aware slice viewer (axial/coronal/sagittal via the image affine, 4-D timepoints, intensity window, voxel/world coordinates); signal files can be handed to the Recordings library.
- **Workbench** — preprocessing pipeline editor over a library recording: ordered op cards (crop, resample, channel selection, band/high/low-pass and notch filters, average reference, bad-channel marking) with reorder, enable/disable and per-op parameters; named pipeline configs save/load/delete; per-step modality compatibility is checked before run; a live estimated-output preview; background execution on `ctx.tasks` with cooperative cancel; export to `<stem>_preprocessed.npy` plus a JSON sidecar with a full provenance record. A batch mode applies the same pipeline to a checked set of recordings — per-file compatibility and error handling, each output registered as a derived recording. Each successful run registers the output as a derived recording linked to its source (`derived_from`) — originals are never modified.
- **Benchmark** — Benchmark Lab: pick one or more library recordings and a set of installed models, choose device/warmup/measured runs, and sweep `obrian.benchmark.Benchmark` over the matrix on a worker (with cancellation). Every run is persisted to `state.db` with the effective config, the resolved recording brief actually fed to each model (modality/sfreq/channels/duration/units/fingerprint — identical input for all models in a sweep) and per-model detail (compatibility, load time, latency mean/median/min–max/std, RSS delta, output shape/dtype, adapter preprocessing provenance). Results show a live summary grid, a run-history panel (view/delete), and a side-by-side comparison table across saved runs.
- **Studio** — Visualization Studio: pick any recording or `.obrian` result/benchmark bundle and render figures with matplotlib — signal waveforms with event markers, Welch PSD spectra, z-normalised channel overlays, PCA embedding scatters for 2-D model outputs, array summaries, and bundle diagnostics (NIfTI volumes stay in the Datasets viewer). Signal files also get an interactive canvas viewer (decimated stacked traces, drag-pan, wheel-zoom, per-channel show/hide chips, event markers) above the figures, and "Compare with…" renders a second file's figures alongside (titles prefixed `B ·`).
- **Projects** — research-project manager: group library recordings, datasets and saved benchmark runs into named projects with a description and free-text notes. Each workspace item carries its own note and resolves live against the library (missing sources are flagged, never silently dropped). Items open their owning page pre-selected, "→ Bench" / "→ Batch" hand the project's recordings to Benchmark Lab or batch Experiments pre-selected, and "Export manifest" writes a self-describing `<name>.project.json` (schema `obrian.project/1`) with project metadata, per-item notes and resolved paths into a chosen folder.
- **Experiments** — guided inference dialog (recording → installed model → compatibility verdict → device → output dir), background execution with elapsed-time status, `.obrian` result bundles saved to the OBrian results directory, a saved-results browser with provenance, and export. Tick up to four result cards to compare them side-by-side (model, version, task, duration, output shape, device, recording) in a comparison panel. A batch panel runs one installed model over a checked set of recordings sequentially on a worker (progress + cooperative cancel between items, per-item ok/error rows, one model load for the whole sweep) and writes `<model>_<recording>_<ts>.obrian` bundles.
- **Tasks** — Task Center: live status and persisted history of every background job (imports, pulls, loads, inference, benchmarks, preprocessing, exports) with progress, messages and cancellation.
- **Settings** — dark/light theme, default device, output directory, About (versions, links).

All long-running work (checkpoint pulls, model loads, recording reads, inference) runs on a `QThreadPool` — the UI stays responsive.

## Recording Explorer

The Recordings page is a full explorer, not just an importer:

- **Library** — persistent index of recording _pointers_ (absolute paths; source files are never moved, modified or deleted). Search plus modality/format/sampling-rate/channel-count/duration/status filters and nine sort orders; cached inspection metadata makes filtering instant.
- **Import** — single-file picker with a metadata probe + confirmation dialog, multi-select, and drag & drop anywhere on the page. Unsupported formats (incl. NIfTI/CIFTI volumes) fail with an explicit reason.
- **Detail tabs** — Overview (metadata grid + validation findings), Channels (per-channel type/unit/bad/position table with viewer toggles), Signal (lazy windowed viewer: pan/zoom, ≤32 channels, column-decimated to ~2400 points, per-channel z-normalise, event markers, "save window as derived `.npy`"), Events & Annotations, Spatial (2-D sensor layout when position metadata exists), Metadata (structured sections + JSON export), Compare (side-by-side factual diff vs any other entry).
- **Annotations** — user markers (onset/duration/text) stored in app state, merged at display time with file-native events read live from the recording; never written back into the source file.
- **Operations** — validate via the SDK (`BrainRecording.findings()`), locate in file manager, export metadata/annotations JSON and BIDS events.tsv, relink a moved file (entry, annotations and history preserved, then re-inspected), remove from library, and hand off to the Experiments wizard.

## Application state

Desktop state lives in `<OBRIAN_HOME>/desktop/state.db` — a SQLite database with ordered, append-only schema migrations (`core/store/db.py`; a legacy `state.json` is imported once on first run). It holds:

- `recordings` — library entries: `id`, `name`, `path`, `modality`, cached inspection fields (`format`, `sfreq`, `n_channels`, `n_samples`, `duration_s`, `file_size`, `subject`, `session`, `task`, `checksum`), `status`/`status_detail`, `last_opened`, `derived_from`, and a `metadata` bag (`shape`, `dtype`, `units`, `has_positions`, `n_events`, `channel_types`, `workbench_ops`). Cached fields are refreshed on open/import/relink; `status: "missing"` is computed live from the filesystem, not stored.
- `annotations` — per-recording user markers `{entry_id, ann_id, onset_s, duration_s, text, created_at, updated_at}`.
- `datasets` — registered dataset roots `{id, name, root, kind, added_at}` (`kind` = `bids`/`plain`).
- `dataset_scans` — cached scan indexes per dataset `{dataset_id, scanned_at, fingerprint, payload}`; re-verified by a cheap filesystem fingerprint on selection and rescanned when the tree changes.
- `tasks` — persisted background-task history `{id, name, status, message, created, finished}`.
- `activity` — capped (50) audit log of imports, exports, annotations, relinks, removals.
- `settings` — key/value store: `theme` (`dark`/`light`/`system`), `default_device`, `output_dir`, `examples_seeded`.

File-native events/annotations are _not_ copied into state — they are read from the recording on demand and merged with user annotations for display/export.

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

Tests use `pytest-qt` with an isolated `OBRIAN_HOME`; page tests exercise the real registry/compatibility code paths without downloading weights.

## Known limitations

- Recordings library is a GUI-side pointer index (the SDK has no library concept); entries reference absolute paths.
- Inference is sequential (one experiment at a time) — concurrent model loads on shared devices are not assumed thread-safe.
- Signal viewer shows a bounded, column-decimated window (≤ 32 channels, ≤ ~2400 points) for inspection — no filtering/ICA/source reconstruction; the spatial view is a 2-D head-coordinate projection and requires position metadata in the file or sidecar.
- The Workbench applies array-level ops only (crop, resample, channel selection, SOS-IIR filters, average reference, bad-channel marking) — no epoching, ICA, artefact rejection or source reconstruction; epoch extraction is not yet an op.
- Studio figures are matplotlib PNGs rendered on demand; the interactive signal canvas covers pan/zoom, per-channel show/hide toggles and event overlays but has no measurements or export — it is a viewer, not an editor.
- NIfTI volumes can be browsed and slice-previewed in Datasets, but remain outside model ingestion — they fail with an explicit reason anywhere a `BrainRecording` is required (CIFTI/GIFTI/MGZ likewise).
- Annotations, cached inspection metadata, datasets and task history live in `<obrian home>/desktop/state.db` (SQLite); file-native events/annotations are read live and merged at display time.
- No PyInstaller bundle yet; run from source or an environment.
- Model-specific extras are installed with the package; individual adapters may still report missing optional deps at load time — errors surface in the UI.
