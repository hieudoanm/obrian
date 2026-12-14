# packages/apps/cross — OBrian Desktop

Native desktop GUI client for the `obrian` SDK — PySide6 + QML. Model lifecycle,
recording formats, compatibility checks and result serialization all live in
`packages/libs/obrian`; nothing scientific is reimplemented in the app. See
`qt/AGENTS.md` for details.

## Layout

- `qt/` (`obrian-desktop`) — the app:
  - `src/obrian_desktop/` — Python package (`python -m obrian_desktop`)
  - QML UI — views over the SDK's model/recording APIs
  - `tests/` — offscreen unit tests (`QT_QPA_PLATFORM=offscreen` via
    `conftest`); `make test-integration`/`test-scientific` run real
    MNE/NIfTI/SNIRF fixtures
  - `scripts/dev.py` — watch-and-restart launcher (`make dev`)

## Commands

Run inside `qt/`:

```bash
uv sync --group dev          # install
uv run pytest                # unit tests (offscreen Qt)
make test-integration        # real fixtures, sha256-verified, cached
make test-scientific         # DSP validation vs MNE + coded findings
uv run ruff check . && uv run ruff format .
obrian-desktop               # launch the app
make dev                     # watch-and-restart launcher
```

## Conventions

- The app is a GUI _client_ of the SDK — do not reimplement model loading,
  recording handling, or result serialization here.
- Unit tests must run headless; integration/scientific suites need the real
  fixtures and are run via the Makefile targets.
