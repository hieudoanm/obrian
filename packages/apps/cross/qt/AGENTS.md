# OBrian Desktop (Qt)

Native desktop app for the `obrian` SDK — PySide6 + QML. It is a GUI _client_ of
the SDK: model lifecycle, recording formats, compatibility checks and result
serialization all live in `packages/libs/obrian`; nothing scientific is
reimplemented here.

## Commands

```bash
cd packages/apps/cross/qt
uv sync --group dev          # install
uv run pytest                # QT_QPA_PLATFORM=offscreen via conftest (unit only)
make test-integration        # real fixtures (MNE/NIfTI/SNIRF), sha256-verified, cached
make test-scientific         # DSP validation vs MNE + coded findings
uv run ruff check . && uv run ruff format .
obrian-desktop               # launch (or: python -m obrian_desktop)
make dev                     # watch-and-restart launcher (scripts/dev.py)
```

## Architecture

- `app.py` — `build_engine(ctx)` wires controllers as QML context properties and
  loads `qml/Main.qml`; `run()` seeds example recordings, bootstraps the SDK
  off-thread and execs the event loop.
- `core/sdk.py` — `DesktopSDK`, the only module that touches `obrian` APIs (lazy
  `BrainRuntime`). **Boundary rule:** UI/controllers never `import obrian` — all
  SDK access goes through `ctx.sdk`. Heavy objects (`BrainRuntime`,
  `BrainRecording`) are created lazily.
- `core/reader.py` — `RecordingReader`, the shared cache for fully-loaded
  `BrainRecording` objects (keyed by path+mtime+size, LRU-bounded, thread-safe).
  Detail view, run wizard and compatibility checks all load through
  `ctx.reader`, never `sdk.load_recording` directly. Call
  `ctx.reader.invalidate()` when a file may have changed.
- `core/inspect/` — package: metadata-only file inspection, bounded windowed
  reads (decimate before materialising), file events, channel positions. Never
  loads a whole recording for browsing.
- `core/op_registry.py` + `core/signal_ops.py` + `core/preprocess.py` —
  workbench op registry (specs, params, modality compatibility via
  `pipeline_issues`), scipy SOS-IIR/array ops (filters chunk `sosfiltfilt` into
  ~256 MiB segments with validated overlap), materialisation, preview,
  `.npy`+sidecar export.
- `core/sdk.py::make_benchmark` — thin factory for `obrian.benchmark.Benchmark`
  (Benchmark Lab page; worker thread only). `controllers/bench/` is a package:
  `session.py` (multi-recording/model selection, device+run config), `runner.py`
  (sweep execution, persistence via `state.save_benchmark_run`),
  `history.py`/`history_rows.py` (run history, view, compare rows),
  `serialize.py` (JSON-safe result payloads + adapter-preprocessing summary).
- `core/bids/` (scan/validate) + `core/bids_export.py`/`bids_tables.py`
  (derivative tree export) — dataset indexing package: entity parsing
  (`entities.py`), file classification (`classify.py`), bounded background
  scanner with progress/cancel/traversal limits (`scan.py`), BIDS hierarchy +
  sidecar aggregation (`build.py`), TSV/JSON sidecar readers (`sidecars.py`),
  structural rule checks (`checks.py`) and the on-demand validator
  (`validate.py`) — filename recognition is NOT compliance checking.
- `core/volume/` — lazy NIfTI access: `proxy.py` (nibabel dataobj proxy,
  affine-aware axial/coronal/sagittal views, 4-D timepoints, LRU cache) +
  `render.py` (normalize/stats/PNG). `__init__.py` keeps the old
  `inspect_volume`/`read_slice`/`volume_series` API.
- `core/validation.py` — coded recording findings (error/warning/info, per-op
  blocking); `core/model_input.py` — `obrian.model-input/1` inspection +
  provenance manifest stamping.
- `core/project_archive.py` — `obrian.project/2` manifest +
  `obrian.project-archive/1` zip import/export with untrusted-archive limits
  (traversal/symlink/duplicates/bomb sizes), sha256 verify, missing-resource
  preservation, privacy `path_mode`.
- `tests/fixtures.py` + `tests/fixtures/registry.yaml` — sha256-verified public
  fixtures (`integration` marker).
- `core/provenance.py` + `core/preprocess_export.py` + `core/snirf_export.py` —
  derivation contract (source/method/params/software versions) embedded in
  `.npy.json` sidecars; export split out of `preprocess.py` for the ≤200-line
  rule.
- `core/state/` + `core/store/` — `DesktopState` over a SQLite store
  (`desktop/state.db`, versioned migrations in `store/db.py`, legacy
  `state.json` auto-imported). Recordings index (cached inspection fields),
  per-recording user annotations, dataset registry, capped activity log,
  settings, persisted task history.
- `core/tasks.py` + `core/workers.py` — unified task system (`ctx.tasks`):
  status model, progress, cooperative cancellation, persisted history;
  `controllers/tasks.py` exposes it to QML. All file/model/inference work is off
  the GUI thread.
- `core/viz/` — figure engine for the Visualization Studio: `__init__.py`
  dispatch, `figures.py` (waveform+events, overlay, arrays), `spectral.py`
  (Welch PSD), `embeddings.py` (PCA scatter), `brain.py` (MNE topomaps +
  `mne.viz.Brain` cortical surface — pyvistaqt backend, fsaverage-gated, never
  auto-downloads), `util.py` (PNG b64 + lazy mpl). `core/studio_signal.py` —
  bounded windowed reads + events for the interactive canvas. `core/bundles.py`
  holds `obrian` bundle loaders used by `DesktopSDK` so the `core/sdk.py`
  boundary is preserved. `controllers/studio/` is a package: `session.py` (file
  list/render), `viewer.py` (interactive signal window, pan/zoom), `runner.py`
  (task routing).
- `controllers/` — one package per page (`recordings/`, `models/`,
  `experiments/`, `datasets/`, `workbench/`, `bench/`, `studio/`, `projects/`)
  plus single-file controllers (`overview.py`, `settings.py`, `tasks.py`), each
  exposing a single QObject facade to QML as `<page>Ctll`. `recordings/` is
  split into
  session/library/detail/annotations/comparison/spatial/signal_view/signal_props/transfer/derive/operations/task_handlers/probe/formatting/builders_*
  modules sharing a `RecordingSession`; `facade.py` preserves the old
  single-controller API. `projects/` splits session/items/export mixins;
  `core/state/ops_projects.py` + migration v8 hold the
  `projects`/`project_items` tables; `core/project_export.py` writes
  `obrian.project/1` manifests. Mixin modules hold behaviour; the controller
  class owns signals + `Property` wrappers.
- `qml/` — `Main.qml` shell + navigation + shared dialogs; `components/` themed
  primitives (`theme.*` context object) plus per-page subdirs (`recordings/`,
  `models/`, `experiments/`, `datasets/`, `workbench/`, `bench/`, `studio/`,
  `tasks/`, `settings/`, `shell/`); `pages/` thin composition roots, one per
  page.
- File-size rule: keep every source file ≤200 lines — split modules/components
  rather than grow a file.

## Conventions

- Long-running work goes through `ctx.tasks.submit(...)`; results return via
  `task_finished`/`task_failed` — never block the GUI thread, and guard stale
  async results (e.g. viewer requests carry a sequence number).
- Recordings library entries are pointers to absolute paths — never
  move/delete/modify source files. User annotations live in `state.db`, never in
  the recording.
- New file formats belong in `core/inspect/` + the SDK loader; unsupported
  neuroimaging (.nii/.gii/CIFTI) must fail with an explicit reason, not
  silently.
- QML: theme everything via `theme.*`; controls live in `qml/components/`; page
  controllers are the only bridge to Python.
- Tests: `tests/` uses `pytest-qt` + `FakeSDK` (duck-typed); `obrian_home`
  fixture isolates `OBRIAN_HOME` per test.
  `test_real_formats.py`/`test_perf.py`/`test_scientific*.py`/`test_acceptance.py`
  are the scientific-validation tier — `make test` excludes `integration`-marked
  tests; docs: `docs/capability-matrix.md`, `docs/perf-baseline.md`.
