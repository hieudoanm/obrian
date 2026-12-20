# Contributing

Keep changes small, typed, and tested.

Dev commands (this is a monorepo package under `packages/libs/obrian`):

```bash
uv sync --all-extras
uv run --all-extras pytest
uv run --all-extras ruff check src tests
uv run --all-extras obrian --help
```

Always pass `--all-extras` (or the extras you need) to `uv run`/`uv sync` — plain `uv run` prunes optional deps like torch/mne/braindecode from `.venv`.
