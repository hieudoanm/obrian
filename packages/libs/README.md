# packages/libs — libraries

Shared libraries that carry the product's core logic. Application packages
(`apps/`, `landing`) compose these libraries; they never reimplement them, and
libraries never depend on applications.

| Path                | Language | Purpose                                                                                                                                                                                            |
| ------------------- | -------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| [`obrian`](obrian/) | Python   | The OBrian runtime itself — `obrian` CLI + package: model registry and lifecycle, data-format ingestion, model adapters, REST API (FastAPI), in-process `BrainRuntime`, and the `BrainClient` SDK. |

## Rules for every library here

- **No dependencies on application packages** — the dependency arrow points
  strictly downward: apps → landing → libs.
- **Heavy dependencies stay optional** — torch, mne and friends live in
  `[project.optional-dependencies]` extras (`hf`, `models`, `serve`, `sdk`,
  `universal-brain`, `brainlm`, ingestion extras), never in the base install.
- **Honest capability reporting** — implemented vs. hardware-verified behavior
  is documented accurately; declared-but-unverified modalities are not presented
  as verified.
- **Reproducible environments** — `uv.lock` is the committed lockfile;
  regenerate with `uv lock` after dependency changes.

## Tooling

Python ≥ 3.12, uv + hatchling, pytest with a **≥90% coverage gate** (adapters
and vendor code omitted), ruff for lint and format:

```bash
cd obrian
uv sync --frozen --extra dev --extra serve --extra sdk --extra hf --extra benchmark
                                 # canonical test env — mirrors CI exactly; add the
                                 # ingestion extras (nifti/parcellate/xdf/neo/nwb) to
                                 # run ingestion tests instead of skipping them
uv run pytest --cov=obrian --cov-report=term-missing --cov-fail-under=90
uv run ruff check .
```

See [`obrian/AGENTS.md`](obrian/AGENTS.md) and
[`obrian/README.md`](obrian/README.md) for the full architecture — adapters,
manifest families, ingestion formats, and the tiered test strategy.
