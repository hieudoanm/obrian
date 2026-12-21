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
  - Detail view with Overview / Channels / Signal / Events & Annotations / Spatial / Metadata / Compare tabs: validation findings, per-channel table (type, unit, bad flag, position availability), a lazy windowed signal viewer (pan/zoom, per-channel toggles, z-normalise, event markers, save-window-as-derived-`.npy`), user annotations stored in app state (never in the source file) with JSON export, a 2-D sensor-layout view when the file carries electrode positions, full structured-metadata export, and side-by-side metadata comparison.
- **Experiments** — guided inference dialog (recording → installed model → compatibility verdict → device → output dir), background execution with elapsed-time status, `.obrian` result bundles saved to the OBrian results directory, a saved-results browser with provenance, and export.
- **Settings** — dark/light theme, default device, output directory, About (versions, links).

All long-running work (checkpoint pulls, model loads, recording reads, inference) runs on a `QThreadPool` — the UI stays responsive.

## Layout

```
src/obrian_desktop/
  app.py               # entry: QApplication, theme, context, page wiring
  __main__.py          # `python -m obrian_desktop`
  core/
    sdk.py             # DesktopSDK — the ONLY module that imports obrian APIs
    inspect.py         # metadata-only file inspection, windowed reads, events, positions
    state.py           # DesktopState — JSON index at <obrian root>/desktop/state.json
    workers.py         # TaskManager/Task — QThreadPool background execution
    context.py         # DesktopContext — dependency injection for pages
    examples.py        # synthetic example recordings seeded on first run
  controllers/         # QML-facing controllers (app, overview, models, recordings, experiments, settings, theme)
  theme/               # design tokens exposed to QML as `theme.*`
  qml/
    Main.qml           # window shell, navigation, dialogs
    components/        # AppButton, Badge, Card, Chip, ConfirmDialog, EmptyState, Icon, Input, NavButton, OptionCombo
    pages/             # overview, models, recordings, experiments, settings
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
- Annotations and cached inspection metadata live in `<obrian home>/desktop/state.json`; file-native events/annotations are read live and merged at display time.
- No PyInstaller bundle yet; run from source or an environment.
- Model-specific extras are installed with the package; individual adapters may still report missing optional deps at load time — errors surface in the UI.
