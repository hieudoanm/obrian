# OBrian

[![CI](https://github.com/hieudoanm/obrian/actions/workflows/ci.yaml/badge.svg)](https://github.com/hieudoanm/obrian/actions/workflows/ci.yaml) [![python coverage](https://codecov.io/gh/hieudoanm/obrian/graph/badge.svg?flag=python)](https://codecov.io/gh/hieudoanm/obrian) [![landing coverage](https://codecov.io/gh/hieudoanm/obrian/graph/badge.svg?flag=landing)](https://codecov.io/gh/hieudoanm/obrian) [![desktop coverage](https://codecov.io/gh/hieudoanm/obrian/graph/badge.svg?flag=desktop)](https://codecov.io/gh/hieudoanm/obrian) [![Python ≥3.12](https://img.shields.io/badge/python-%E2%89%A53.12-blue?logo=python&logoColor=white)](packages/python/pyproject.toml) [![models](https://img.shields.io/badge/models-60-orange)](packages/python/src/obrian/manifests/) [![license](https://img.shields.io/badge/license-MIT-green)](LICENSE)

**OBrian — the omni runtime for open brain foundation models.**

A local-first runtime for pretrained brain foundation models — the Ollama experience for EEG, MEG, iEEG, fMRI and fNIRS. One CLI (`obrian`), one Python SDK and one local REST API to discover, install and run 60 published models on your own hardware. No cloud, no API keys, no account.

## Features

- **60 model adapters** — Universal Brain, Brain-OF, BrainOmni, BIOT, CBraMod, BENDR, LaBraM, REVE, LUNA, BrainBERT, Brant, BrainLM, EEGPT, CodeBrain, NeuroRVQ, EEG-DINO (small + medium), EpiNT, MIRepNet, BIOT-PREST, BIOT-SHHS, JungMAE (fNIRS), SleepFM, BrainOmni Tiny, four STEEGFormer variants, two Signal-JEPA, SleepFM Stager, Pratibha2, MEGXL (MEG), MVPFormer, DuIN and MAPA (iEEG), CORTEG, DIVER-1, MtReNIRS, ZUNA, GeoNIRS-Large, Signal-JEPA Contextual/PostLocal and the Universal Brain XTiny/Tiny/Small sizes — each wrapping the upstream implementation with its real preprocessing contract.
- **Scientific provenance** — every inference records the original and actual sampling rate, resampling method, scaling/normalisation, channel selection and order, windowing, discarded samples, requested vs actual device, model and checkpoint revision, and SHA-256 checkpoint hashes.
- **Honest device reporting** — `cpu`, Apple Silicon `mps` and `cuda[:N]`; provenance reports the device the model parameters actually live on, never a claimed one.
- **Transactional installs** — checkpoints download into a temp dir under a per-model lock and commit atomically; pinned upstream revisions and pull-time checksums are recorded. Failed pulls leave nothing behind.
- **Local REST API + SDK** — FastAPI server (localhost by default, opt-in remote bind with mandatory API key) and a thin `BrainClient`.
- **fNIRS done right** — per-channel units distinguish optical density (OD) from haemoglobin concentration (M); MEG keeps magnetometer/gradiometer geometry; iEEG is not confused with EEG.

## Install

OBrian is **not published on PyPI yet** — install from the GitHub release assets. `latest` is a rolling build; versioned tags expose immutable wheels and sdists.

```bash
uv tool install 'obrian[models,hf,serve] @ https://github.com/hieudoanm/obrian/releases/download/latest/obrian.tar.gz'
```

Or from a source checkout: `cd packages/python && uv sync --extra dev`.

Extras: `[hf]` Hugging Face downloads · `[models]` torch + MNE + SciPy · `[serve]` FastAPI/uvicorn · `[sdk]` httpx client · model-family extras (`[braindecode]` for the 9 braindecode adapters, `[brainof]`, `[brainlm]`, `[universal-brain-base]`) pull only that family's dependencies.

## Quickstart

```bash
obrian search                        # browse the registry
obrian pull biot-six-datasets                     # download checkpoint (fingerprints recorded)
obrian run biot-six-datasets --input rec.fif --modality eeg \
    --output emb.npz --metadata provenance.json
obrian ps                            # models loaded by live processes
obrian serve --port 11435            # REST API on 127.0.0.1
```

Python:

```python
from obrian import BrainRuntime

runtime = BrainRuntime()
handle = runtime.load("biot-six-datasets", device="auto")
result = handle.encode(recording)   # recording: BrainRecording
print(result["output"]["shape"], result["provenance"])
runtime.unload("biot-six-datasets")
```

## Models

| No. | Model | Published modalities | Implemented | Inference-verified |
| --- | --- | --- | --- | --- |
| 01 | bbl | meg | meg | meg (MPS) |
| 02 | bendr | eeg | eeg | eeg (MPS) |
| 03 | biot-six-datasets | eeg | eeg | eeg (MPS) |
| 04 | biot-prest | eeg | eeg | eeg (MPS) |
| 05 | biot-shhs | eeg | eeg | eeg (MPS) |
| 06 | brainbert | ieeg | ieeg | ieeg (MPS) |
| 07 | brainlm | fmri | fmri (A424 parcels `.npy`) | fmri (MPS) |
| 08 | brainof | eeg, meg, fmri | all three | eeg (MPS) |
| 09 | brainomni-base | eeg, meg | eeg | eeg (MPS) |
| 10 | brainomni-tiny | eeg | eeg | eeg (MPS) |
| 11 | braintokenizer | eeg | eeg | eeg (MPS) |
| 12 | brant | ieeg | ieeg | ieeg (MPS) |
| 13 | cbramod | eeg | eeg | eeg (MPS) |
| 14 | codebrain | eeg | eeg | eeg (MPS) |
| 15 | corteg-small | ieeg | ieeg | ieeg (MPS) |
| 16 | corteg-stanford-pooled | ieeg | ieeg | ieeg (MPS) |
| 17 | diver-01s-tiny | ieeg | ieeg | ieeg (MPS) |
| 18 | diver-1s-small | ieeg, eeg | ieeg | ieeg (MPS) |
| 19 | duin | ieeg | ieeg | ieeg (MPS) |
| 20 | eegdino-small | eeg | eeg | eeg (MPS) |
| 21 | eegdino-medium | eeg | eeg | eeg (MPS) |
| 22 | eegpt | eeg | eeg | eeg (MPS) |
| 23 | epint | eeg | eeg | eeg (MPS) |
| 24 | geonirs-base | fnirs | fnirs | fnirs (MPS) |
| 25 | geonirs-large | fnirs | fnirs | fnirs (MPS) |
| 26 | jungmae | fnirs | fnirs | fnirs (MPS) |
| 27 | labram | eeg | eeg | eeg (MPS) |
| 28 | luna | eeg | eeg | eeg (MPS) |
| 29 | mapa | ieeg | ieeg | ieeg (MPS) |
| 30 | megxl | meg | meg | meg (MPS) |
| 31 | mirepnet | eeg | eeg | eeg (MPS) |
| 32 | mtrenirs | fnirs | fnirs | fnirs (MPS) |
| 33 | mvpformer-m-pretrained | ieeg | ieeg | ieeg (MPS) |
| 34 | mvpformer-m-swec | ieeg | ieeg | ieeg (MPS) |
| 35 | mvpformer-s | ieeg | ieeg | ieeg (MPS) |
| 36 | mvpformer-s-fnusa | ieeg | ieeg | ieeg (MPS) |
| 37 | mvpformer-s-mayo | ieeg | ieeg | ieeg (MPS) |
| 38 | mvpformer-s-swec | ieeg | ieeg | ieeg (MPS) |
| 39 | neurorvq | eeg | eeg | eeg (MPS) |
| 40 | pratibha2 | eeg | eeg | eeg (MPS) |
| 41 | reve | eeg | eeg | eeg (MPS) |
| 42 | samba-100s | eeg | eeg | eeg (MPS) |
| 43 | samba-2s | eeg | eeg | eeg (MPS) |
| 44 | signal-jepa | eeg | eeg | eeg (MPS) |
| 45 | signal-jepa-without-chans | eeg | eeg | eeg (MPS) |
| 46 | signaljepa-pretrained | eeg | eeg | eeg (MPS) |
| 47 | signaljepa-contextual | eeg | eeg | eeg (MPS) |
| 48 | signaljepa-postlocal | eeg | eeg | eeg (MPS) |
| 49 | signaljepa-prelocal | eeg | eeg | eeg (MPS) |
| 50 | sleepfm | eeg | eeg | eeg (MPS) |
| 51 | sleepfmstager | eeg | eeg | eeg (MPS) |
| 52 | steegformer-base | eeg | eeg | eeg (MPS) |
| 53 | steegformer-large | eeg | eeg | eeg (MPS) |
| 54 | steegformer-largev2 | eeg | eeg | eeg (MPS) |
| 55 | steegformer-small | eeg | eeg | eeg (MPS) |
| 56 | universal-brain-base | eeg, meg, ieeg, fnirs, fmri | all five | eeg (MPS) |
| 57 | universal-brain-small | eeg, meg, ieeg, fnirs, fmri | all five | eeg (MPS) |
| 58 | universal-brain-tiny | eeg, meg, ieeg, fnirs, fmri | all five | eeg (MPS) |
| 59 | universal-brain-xtiny | eeg, meg, ieeg, fnirs, fmri | all five | eeg (MPS) |
| 60 | zuna | eeg | eeg | eeg (MPS) |

Verification is **per modality**, not per model. The `examples/models/single/` notebooks run real inference on Apple Silicon MPS for exactly one modality per model (`eeg` for most, `ieeg` for brainbert/brant/mvpformer-_/duin/mapa, `fmri` for brainlm, `meg` for megxl/bbl, `fnirs` for jungmae/geonirs-base/geonirs-large/mtrenirs, `ieeg` for corteg-_/diver-_, `eeg` for signaljepa-contextual/postlocal/zuna/universal-brain-_). Other published modalities are implemented and covered by weight-free tests, but have not been inference-verified — for example, a verified Universal Brain EEG run does **not** imply its MEG, iEEG, fNIRS or fMRI paths are verified. BrainOmni publishes MEG upstream, but the v0.1 adapter implements EEG only. CPU and CUDA are supported by the device layer but not hardware-verified (see each manifest's `verification` section and `obrian show <model>`). Weight licences vary — check `obrian show <model>`; Universal Brain weights are CC BY-NC 4.0 (non-commercial).

## Input formats

`.fif .edf .bdf .vhdr .snirf .nir .hdr` via MNE, `.npy/.npz` arrays with an optional `<file>.json` sidecar (`sampling_rate`, `modality`, `units`, `channel_names`, `channel_units`). fMRI currently means parcellated time series (BrainLM: A424 `.npy`); NIfTI/CIFTI ingestion is planned, not implemented. Missing or invalid sampling rates are rejected, never guessed.

## Repository layout

| Path | What it is |
| --- | --- |
| `packages/python` | `obrian` package + `obrian` CLI (uv project) |
| `packages/landing` | Next.js 16 static-export site → GitHub Pages |
| `examples/models/` | Executed notebooks: `all.ipynb` compares all EEG models |
| `examples/benchmark/` | Benchmark Lab notebooks: compare models on one recording (16:9 figure export) |
| `docs/` | Requirements, features, architecture, API spec |

## Development

```bash
cd packages/python
uv sync --extra dev
uv run pytest          # unit + adapter contract, no weights needed
uv run ruff check .

pnpm install   # JS workspace at repo root (packages/landing)
pnpm --filter @obrian/landing run typecheck
pnpm --filter @obrian/landing run lint
pnpm --filter @obrian/landing run build   # static export → out/
```

Real-checkpoint validation lives in the executed `examples/models/` notebooks — run them manually on your hardware; they are not part of CI.

## License

MIT for the code. Model weights keep their own licences — check each manifest (`obrian show <model>`) before use.
