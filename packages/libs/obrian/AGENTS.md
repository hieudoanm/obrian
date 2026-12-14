# AGENTS.md — packages/libs/obrian

`obrian` — the Python package behind OBrian: the `obrian` CLI (typer), the
`obrian` package (registry, model lifecycle, data formats, model adapters,
FastAPI REST API, in-process `BrainRuntime`, researcher SDK, remote
`BrainClient`/`AsyncBrainClient`). See the repo-root `AGENTS.md` for
repository-wide conventions; `README.md` is the user-facing reference.

## Commands

```bash
uv sync --frozen --extra dev --extra serve --extra sdk --extra hf --extra benchmark
                                 # canonical test env — mirrors CI exactly
                                 # (serve/sdk needed by test_api/test_sdk;
                                 #  models/mne/torch-dependent tests skip without 'models')
uv run pytest --cov=obrian --cov-report=term-missing --cov-fail-under=90
                                 # unit tests + coverage gate (adapters/vendor omitted)
uv run pytest tests/unit/test_sdk_v2.py -q   # single file
uv run ruff check .    # lint (line-length 100, py312 target)
uv run ruff format .   # format — CI enforces --check
uv build               # wheel + sdist → dist/ (hatchling)
```

After changing `pyproject.toml` dependencies: `uv lock` (CI installs with
`--frozen`, so the lockfile must be committed).

## Structure

```
src/
├── obrian/
│   ├── __init__.py          # public API: BrainRuntime, ModelHandle, BrainRecording,
│   │                        #   BrainDataset, BrainPipeline, BrainComparator,
│   │                        #   BrainResult, BatchResult, __version__
│   ├── cli/main.py          # typer app — commands: version, search, pull, list,
│   │                        #   show, inspect, ps, rm, run, serve
│   ├── api/app.py           # FastAPI factory create_app(); REST endpoints + auth,
│   │                        #   input-dir allowlist, 10 MB body cap, request_id
│   ├── core/
│   │   ├── runtime.py       # BrainRuntime + ModelHandle — load/unload lifecycle,
│   │   │                    #   context-manager refcounting, encode, encode_batch
│   │   ├── result.py        # BrainResult (Mapping-compatible) + BatchResult/
│   │   │                    #   BatchFailure; npz/json export
│   │   ├── config.py        # Config — ~/.obrian root, OBRIAN_HOME override,
│   │   │                    #   legacy ~/.open-brain fallback
│   │   ├── device.py        # detect_device() — auto/cpu/mps/cuda[:N]
│   │   ├── registry.py      # YAML manifest registry (built-in + extra dirs)
│   │   ├── model_manager.py # install state, checkpoint hashes/revisions,
│   │   │                    #   mark_loaded/mark_unloaded (pid-tagged ps state)
│   │   ├── downloader.py    # transactional HF pulls (temp dir → verify → rename)
│   │   ├── provenance.py    # collect_provenance(), write_provenance(),
│   │   │                    #   write_run_output() (CLI --output path)
│   │   ├── preprocessing.py # PreprocessingRecord + window_stats()
│   │   ├── inspection.py    # `obrian inspect` — metadata-only model reports
│   │   ├── release.py       # release validation + `obrian version` plumbing
│   │   └── exceptions.py    # OpenBrainError hierarchy (see README "Errors")
│   ├── data/
│   │   ├── recording.py     # BrainRecording — constructors, inspection,
│   │   │                    #   resample/select_channels/crop transforms
│   │   ├── dataset.py       # BrainDataset — lazy entries, sidecars, filtering
│   │   └── formats/         # load_recording() — numpy (.npy/.npz) + MNE
│   │                        #   (.fif/.edf/.bdf/.vhdr/.snirf/.nir/.hdr,
│   │                        #   preload=False, data stays a path)
│   ├── models/
│   │   ├── base.py          # BaseModelAdapter ABC: load/unload/
│   │   │                    #   validate_input/encode/get_info
│   │   ├── loader.py        # load_adapter(manifest, model_dir)
│   │   ├── manifest.py      # ModelManifest schema + per-modality verification
│   │   └── adapters/<name>/ # one dir per model family; shared helpers in
│   │                        #   _shared.py and braindecode_base.py
│   ├── pipeline.py          # BrainPipeline — file/recording/dataset → result
│   ├── compare.py           # BrainComparator — factual multi-model comparison
│   ├── benchmark/           # Benchmark Lab (latency) + leaderboard:
│   │                        #   tasks*.py task registry (MOABB EEG loaders,
│   │                        #   lazy deps), probe.py frozen-embedding
│   │                        #   logistic probe, leaderboard.py ranked JSON
│   │                        #   (schema obrian-leaderboard/1), bench.py
│   │                        #   LeaderboardRunner behind `obrian bench`
│   ├── sdk/client.py        # BrainClient + AsyncBrainClient over shared
│   │                        #   _Endpoints; typed Remote* errors
│   └── manifests/            # 155 model manifests in family subfolders — force-included in the wheel
tests/unit/                  # weight-free unit + adapter-contract tests
    test_runtime.py test_sdk.py test_sdk_v2.py   # core, client, v0.2 SDK
    test_api.py test_cli.py test_compat.py       # REST, CLI, aliases
    test_formats.py test_provenance.py ...       # per-module coverage
docs/sdk.md                  # SDK reference (mirrors README SDK section)
```

`examples/models/` (repo root) holds the Tier-3 verification scripts —
`single/**/*.py` per adapter (family-grouped, run on cpu+cuda by workers.yaml
via `OBRIAN_DEVICE`), `all.ipynb`, `sdk-tour.ipynb`.

## Conventions

- Python ≥ 3.12; dependency versions are unpinned ranges in `pyproject.toml`;
  `uv.lock` is the lockfile — regenerate with `uv lock` after dep changes.
- Optional features live in `[project.optional-dependencies]`: `hf`, `models`
  (torch+mne), `serve`, `sdk`, `universal-brain`, `braindecode`, `brainlm`,
  `brainof`, `dev`. Heavy deps stay out of the base install; base deps are
  typer/rich/pydantic/pyyaml/numpy/scipy only.
- Model adapters live in `src/obrian/models/adapters/<name>/`; manifests in
  `src/obrian/manifests/**/*.yaml` (family subfolders: `facebook/` = Universal
  Brain, `braindecode/` = BraindecodeEegAdapter models, plus per-family dirs;
  single-model manifests stay at root) are force-included into the wheel — keep
  the hatch `force-include`/`packages` mapping in sync when adding either.
- Most EEG/iEEG/fNIRS adapters subclass `BraindecodeEegAdapter`
  (`adapters/braindecode_base.py`) and share helpers in `adapters/_shared.py`
  (extraction, resampling, filtering, scaling, windowing) — extend those instead
  of duplicating preprocessing; every filter/scale must be recorded in
  provenance.
- Adapter contract (`models/base.py`): `load(device)`, `unload()`,
  `validate_input(data, modality)`, `encode(data, **kwargs)`, `get_info()`.
  Adapters must not resample/filter silently — preprocessing goes through
  `_shared.py` helpers and lands in the result's `preprocessing` provenance
  record.
- Manifests declare per-modality `verification`: `implemented` / `tested` /
  `inference_verified` / `hardware_verified` — never claim more than was
  actually run.
- Public API additions go through `obrian/__init__.py` `__all__`; internal
  helpers stay unexported. The `obr` CLI alias has been removed — use
  `obrian`/`obrian.cli.main:app`.
- Error handling: raise `OpenBrainError` subclasses from `core/exceptions.py`
  with actionable messages; never leak tracebacks to CLI users
  (`cli/main.py::_fail` renders them).

## Lifecycle invariants (do not regress)

- `ModelHandle.unload()` must update `BrainRuntime._loaded` — it delegates to
  `runtime._drop()`; never call `adapter.unload()` directly from handle code.
- One `ModelHandle` per model per runtime; `load()` returns it only when the
  resolved device matches, else `ValidationError`.
- `with` contexts refcount via `runtime._acquire/_release`; last exit unloads.
- `encode_batch` consumes iterables lazily (no `list()` materialisation);
  `on_progress(completed, total, result)` gets `total=None` for unsized inputs.
- `BrainDataset` stays lazy — entries are paths+metadata; `dataset[i]`/iteration
  loads one recording at a time. `BrainPipeline._run_dataset` must keep
  streaming.
- Recording transforms return new objects and append to
  `metadata["operations"]`; file-backed recordings can't be transformed (raise,
  don't silently load).

## Validation

- `uv run pytest --cov=obrian --cov-fail-under=90` — ≥90% outside
  `models/adapters/` + `vendor/` (omitted in `[tool.coverage.run]`).
- `uv run ruff check .` + `uv run ruff format --check .` clean.
- CI (`.github/workflows/ci.yaml`) runs the pytest matrix on Python
  3.12/3.13/3.14 with the same extras as above — verify locally with
  `uv run --python 3.12|3.13|3.14 ...` when touching version-sensitive code.
- mypy is in dev deps but not clean repo-wide (missing stubs for yaml/mne/scipy,
  a few real errors) — do not add it to CI until fixed.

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
  `(n_grayordinates, T)` with structure breakdown; `parcellate` extra +
  `obrian run --parcellate` turn voxel volumes into Schaefer-100/400/1000 ROI
  series via nilearn. fNIRS input goes through MNE/SNIRF.
  `reve*`/`luna`/`barista-coords` require MNE files (electrode positions from
  the header).
- Real-inference verification (`examples/models/single/**/*.py`, MPS) covers
  exactly one modality per model — `eeg` for most, `ieeg` for
  brainbert/brant/mvpformer-_/corteg-_/duin/mapa/diver-*, `fmri` for
  brainlm/cortexmae/braingfm/brainsemantoks/fmri-lm, `eeg` for
  spera-eeg/neuralace-eeg, `meg` for megxl/bbl/meggpt (meggpt pending), `fnirs`
  for jungmae/geonirs-base/geonirs-large/mtrenirs. Declared modalities beyond
  the notebook's are implemented but not hardware-verified.
- CPU/CUDA device paths exist but are not hardware-verified;
  `torch`/`mne`-dependent tests skip in the CI env (no `models` extra).
- Remote client covers only endpoints the REST API actually implements — no fake
  job/upload semantics.
