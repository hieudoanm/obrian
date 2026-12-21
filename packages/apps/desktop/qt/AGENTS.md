# OBrian Desktop (Qt)

Native desktop app for the `obrian` SDK — PySide6 + QML. It is a GUI _client_ of the SDK: model lifecycle, recording formats, compatibility checks and result serialization all live in `packages/libs/obrian`; nothing scientific is reimplemented here.

## Commands

```bash
cd packages/apps/desktop/qt
uv sync --group dev          # install
uv run pytest                # QT_QPA_PLATFORM=offscreen via conftest
uv run ruff check . && uv run ruff format .
obrian-desktop               # launch (or: python -m obrian_desktop)
make dev                     # watch-and-restart launcher (scripts/dev.py)
```

## Architecture

- `app.py` — `build_engine(ctx)` wires controllers as QML context properties and loads `qml/Main.qml`; `run()` seeds example recordings, bootstraps the SDK off-thread and execs the event loop.
- `core/sdk.py` — `DesktopSDK`, the only module that touches `obrian` APIs (lazy `BrainRuntime`).
- `core/inspect.py` — metadata-only file inspection, bounded windowed reads (decimate before materialising), file events, channel positions. Never loads a whole recording for browsing.
- `core/state.py` — `DesktopState`, JSON at `<OBRIAN_HOME>/desktop/state.json`: recordings index (cached inspection fields), per-recording user annotations, capped activity log, settings.
- `core/workers.py` — `TaskManager`/`QThreadPool`; all file/model/inference work is off the GUI thread.
- `controllers/` — one QObject controller per page, exposed to QML as `<page>Ctl`. Signals carry events (dialogs, errors); `Property`/`Slot` carry data.
- `qml/` — `Main.qml` shell + navigation + shared dialogs; `components/` themed primitives (`theme.*` context object); `pages/` one QML file per page.

## Conventions

- Long-running work goes through `ctx.tasks.submit(...)`; results return via `task_finished`/`task_failed` — never block the GUI thread, and guard stale async results (e.g. viewer requests carry a sequence number).
- Recordings library entries are pointers to absolute paths — never move/delete/modify source files. User annotations live in `state.json`, never in the recording.
- New file formats belong in `core/inspect.py` + the SDK loader; unsupported neuroimaging (.nii/.gii/CIFTI) must fail with an explicit reason, not silently.
- QML: theme everything via `theme.*`; controls live in `qml/components/`; page controllers are the only bridge to Python.
- Tests: `tests/` uses `pytest-qt` + `FakeSDK` (duck-typed); `obrian_home` fixture isolates `OBRIAN_HOME` per test.
