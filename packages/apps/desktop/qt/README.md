# OBrian Desktop

OBrian Desktop — a native desktop application for discovering, installing, inspecting and running pretrained brain models from the [OBrian](https://github.com/hieudoanm/obrian) ecosystem. Built with **Python + PySide6 (Qt 6)** and **pyqtgraph**.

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
- **Recordings** — import `.npy/.npz/.fif/.edf/.bdf/.vhdr/.snirf/.nir/.hdr` files into a persistent library (pointers only — source files are never moved or deleted), metadata + validation findings, and a pyqtgraph multichannel signal preview with decimation.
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
    state.py           # DesktopState — JSON index at <obrian root>/desktop/state.json
    workers.py         # TaskManager/Task — QThreadPool background execution
    context.py         # DesktopContext — dependency injection for pages
  theme/               # design tokens + QSS (dark default, light available)
  components/          # Page, PageHeader, Badge, EmptyState
  navigation/          # sidebar
  windows/             # MainWindow shell
  pages/               # overview, models, recordings, experiments, settings
  visualizations/      # pyqtgraph signal viewer (lazy import)
  resources/           # app logo (from repo assets/branding)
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
- Signal preview is for inspection: first N channels, time-decimated; no filtering/ICA/source reconstruction.
- No PyInstaller bundle yet; run from source or an environment.
- Model-specific extras are installed with the package; individual adapters may still report missing optional deps at load time — errors surface in the UI.
