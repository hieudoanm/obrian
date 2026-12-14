# Contributing to OBrian Desktop

See [`AGENTS.md`](AGENTS.md) for architecture and conventions, and [`README.md`](README.md) for features and application state.

Quick start:

```bash
uv sync --group dev
uv run pytest
uv run ruff check . && uv run ruff format .
```

All changes must keep the test suite green (`QT_QPA_PLATFORM=offscreen` is handled by the test config). File I/O and model work belong on `ctx.tasks` workers; the GUI thread only handles small payloads.
