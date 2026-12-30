# AGENTS.md — obrian

`obrian` (OBrian) — the omni runtime for open brain foundation models (the
Ollama experience for EEG, MEG, iEEG, fMRI and fNIRS). Monorepo: Python
CLI/SDK/REST package plus a Next.js landing site deployed to GitHub Pages.

## Structure

- `packages/libs/obrian` — `obrian` uv project: `obrian` CLI (typer) + `obrian`
  package (registry, model lifecycle, data formats, adapters, REST API via
  FastAPI, in-process `BrainRuntime`, `BrainClient` SDK under the `sdk` extra).
  Own README/pyproject/docs/tests — see `packages/libs/obrian/README.md`.
- `packages/landing` — Next.js 16 static-export site (own AGENTS.md); `/`,
  `/downloads`, `/models`, `/docs` → GitHub Pages at
  `https://hieudoanm.github.io/obrian/` (`basePath: "/obrian"`).

## Commands

```bash
cd packages/libs/obrian
uv sync --frozen --extra dev --extra serve --extra sdk --extra hf --extra benchmark \
    --extra nifti --extra parcellate --extra xdf --extra neo --extra nwb
                                 # test extras (serve/sdk needed by test_api/test_sdk);
                                 # ingestion extras so their tests run instead of skipping
uv run pytest --cov=obrian --cov-report=term-missing --cov-fail-under=90
                                 # unit tests + coverage (adapters/vendor omitted)
uv run ruff check .    # lint (line-length 100, py312)
uv run ruff format .   # format

# JS workspace (pnpm — packages/landing only; cli is Python)
pnpm install                                    # root; generates pnpm-lock.yaml
pnpm --filter @obrian/landing run lint
pnpm --filter @obrian/landing run typecheck
pnpm --filter @obrian/landing run test           # vitest
pnpm --filter @obrian/landing run test:coverage  # 90% thresholds
pnpm --filter @obrian/landing run build   # → packages/landing/out/
```

## Conventions

- Python ≥ 3.12; dependency versions unpinned ranges in `pyproject.toml`,
  `uv.lock` is the lockfile — regenerate with `uv lock` after dep changes.
- Optional features live in `[project.optional-dependencies]` (`hf`, `models`,
  `serve`, `sdk`, `universal-brain`, `brainlm`, `dev`) — heavy deps (torch, mne)
  stay out of the base install.
- Model adapters live in `src/obrian/models/adapters/<name>/`; manifests in
  `src/obrian/manifests/**/*.yaml` (family subfolders: `facebook/` = Universal
  Brain, `braindecode/` = BraindecodeEegAdapter models, plus per-family dirs;
  single-model manifests stay at root) are force-included into the wheel — keep
  the hatch `force-include` mapping in sync.
- Landing: `output: "export"` must stay; `basePath`/`assetPrefix` are `/obrian`
  in production only.
- Tests: Tier 1 unit + Tier 2 adapter-contract tests under
  `packages/libs/obrian/tests/unit` (no weights needed). Tier 3 real-inference
  checks are the executed `examples/models/` notebooks — run manually, not in
  CI.

## Validation

- `uv run pytest --cov … --cov-fail-under=90` (≥90% outside
  `models/adapters/`+`vendor/`) + `uv run ruff check .` clean in
  `packages/libs/obrian`.
- `pnpm run lint`/`typecheck`/`build` clean in `packages/landing`.
- mypy is in dev deps but not clean repo-wide (missing stubs for yaml/mne/
  scipy, a few real errors) — do not add it to CI until fixed.

## Known limits

- 155 model manifests. fMRI ingestion is parcellated time series (BrainLM: A424
  `.npy`; CortexMAE: Schaefer-400 `.npy`; Brain-Semantoks: 457-ROI `.npy`;
  fMRI-LM: 450-ROI `.npy`; BrainGFM: Schaefer-100 FC `.npy`; F-BERT: 450-ROI
  `.npy`; BrainDiT: 424-ROI AA424 `.npy`) plus BrainMass (Schaefer-100 series),
  BrainSymphony (450-ROI series), BrainHarmony (Schaefer-400 series, length
  multiple of 48), MnemoDyn (atlas-parcellated series, exactly 1200 timepoints —
  490 for the UK Biobank variant), plus 4-D voxel volumes for NeuroSTORM
  (96³x20-frame clips), Omni-fMRI (96³x40-frame clips), SwiFT and NeuroMamba via
  `.npy`/`from_array`; Universal Brain's upstream processor takes CIFTI.
  NIfTI/CIFTI ingestion IS implemented (`nifti` extra): `.nii`/`.nii.gz` load as
  4-D voxel recordings carrying affine+TR, `.dtseries.nii` load transposed to
  `(n_grayordinates, T)` with structure breakdown, `.ptseries.nii` load as
  parcel series with parcel names as channels, `.func.gii` GIFTI surface series
  load as (vertices, T) with geometry/label files rejected; MNE-dispatched
  formats include EEGLAB `.set`, CTF `.ds`, KIT `.sqd`/`.con`, Neuroscan `.cnt`,
  EGI `.mff`, Persyst `.lay` and GDF `.gdf`; `xdf`/`neo`/`nwb` extras add Lab
  Streaming Layer, Blackrock/Neuralynx/Plexon and NWB ingestion — all in-memory
  loaders with honest stream/segment selection (never merged) and jitter
  reporting instead of resampling; `parcellate` extra +
  `obrian run --parcellate` turn voxel volumes into Schaefer-100/400/1000 ROI
  series via nilearn. fNIRS input goes through MNE/SNIRF.
  `reve*`/`luna`/`barista-coords` require MNE files (electrode positions from
  the header).
- Real-inference verification (`examples/models/single/**/*.py`, MPS) covers
  exactly one modality per model — `eeg` for most, `ieeg` for
  brainbert/brant/mvpformer-_/duin/mapa, `fmri` for
  brainlm/cortexmae/braingfm/brainsemantoks/fmri-lm, `eeg` for
  spera-eeg/neuralace-eeg, `meg` for megxl/bbl/meggpt, `fnirs` for
  jungmae/geonirs-base/geonirs-large/mtrenirs, `ieeg` for corteg-_/diver-_,
  `eeg` for signaljepa-contextual/postlocal/zuna/universal-brain-_) — the
  remaining verified adapters. Declared modalities beyond the notebook's (e.g.
  universal-brain-base meg/ieeg/fnirs/fmri, brainof meg/fmri) are implemented
  but not hardware-verified.
