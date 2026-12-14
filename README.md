# OBrian

[![CI](https://github.com/hieudoanm/obrian/actions/workflows/ci.yaml/badge.svg)](https://github.com/hieudoanm/obrian/actions/workflows/ci.yaml) [![PyPI](https://img.shields.io/pypi/v/obrian?logo=pypi&logoColor=white)](https://pypi.org/project/obrian/) [![Python ≥3.12](https://img.shields.io/badge/python-%E2%89%A53.12-blue?logo=python&logoColor=white)](packages/libs/obrian/pyproject.toml) [![models](https://img.shields.io/badge/models-90-orange)](packages/libs/obrian/src/obrian/manifests/) [![license](https://img.shields.io/badge/license-MIT-green)](LICENSE)

**OBrian — the omni runtime for open brain foundation models.**

A local-first runtime for pretrained brain foundation models — the Ollama experience for EEG, MEG, iEEG, fMRI and fNIRS. One CLI (`obrian`), one Python SDK and one local REST API to discover, install and run 90 published models on your own hardware. No cloud, no API keys, no account.

## Features

- **90 model adapters** — Universal Brain, Brain-OF, BrainOmni, BIOT, CBraMod, BENDR, LaBraM, REVE, LUNA, BrainBERT, Brant, BrainLM, EEGPT, CodeBrain, NeuroRVQ, EEG-DINO (small + medium), EpiNT, MIRepNet, BIOT-PREST, BIOT-SHHS, JungMAE (fNIRS), SleepFM, BrainOmni Tiny, four STEEGFormer variants, two Signal-JEPA, SleepFM Stager, Pratibha2, MEGXL (MEG), MVPFormer, DuIN and MAPA (iEEG), CORTEG, DIVER-1, MtReNIRS, ZUNA, GeoNIRS-Large, Signal-JEPA Contextual/PostLocal, CortexMAE, BrainGFM, Brain-Semantoks and fMRI-LM (fMRI), SPERA and Neuralace (EEG), MEG-GPT (MEG source-space parcels), PopT (iEEG), EEG-VJEPA ViT-M/ViT-B, Neuro-GPT, NeuroLM-B/L/XL, F-BERT-1M/8M, Brain-OF Large, SPOTR, LUNA Large/Huge, MENDR, Neuralace raw/codec, PanLUNA, BrainPro and EEG-X (EEG), NeuroSTORM, Omni-fMRI, BrainDiT and Brain-JEPA (fMRI volumes/ROI series), and the Universal Brain XTiny/Tiny/Small sizes — each wrapping the upstream implementation with its real preprocessing contract.
- **Scientific provenance** — every inference records the original and actual sampling rate, resampling method, scaling/normalisation, channel selection and order, windowing, discarded samples, requested vs actual device, model and checkpoint revision, and SHA-256 checkpoint hashes.
- **Honest device reporting** — `cpu`, Apple Silicon `mps` and `cuda[:N]`; provenance reports the device the model parameters actually live on, never a claimed one.
- **Transactional installs** — checkpoints download into a temp dir under a per-model lock and commit atomically; pinned upstream revisions and pull-time checksums are recorded. Failed pulls leave nothing behind.
- **Local REST API + SDK** — FastAPI server (localhost by default, opt-in remote bind with mandatory API key) and a thin `BrainClient`.
- **fNIRS done right** — per-channel units distinguish optical density (OD) from haemoglobin concentration (M); MEG keeps magnetometer/gradiometer geometry; iEEG is not confused with EEG.
- **OBrian Desktop** — a native PySide6/QML app (`packages/apps/desktop/qt`): model catalogue with install/load/compatibility, a recording explorer (library, signal viewer, annotations, spatial layout, comparison, derived exports), a guided experiment runner and `.obrian` result browser — all on the same `obrian` SDK.

## Install

OBrian is published on [PyPI](https://pypi.org/project/obrian/) — install with `uv` or `pip`.

```bash
uv tool install 'obrian[models,hf,serve]'
```

Or from a source checkout: `cd packages/libs/obrian && uv sync --extra dev`.

Extras: `[hf]` Hugging Face downloads · `[models]` torch + MNE + SciPy · `[serve]` FastAPI/uvicorn · `[sdk]` httpx client · model-family extras (`[braindecode]` for the 10 braindecode adapters, `[brainof]`, `[brainlm]`, `[cortexmae]`, `[braingfm]`, `[brainsemantoks]`, `[fmri-lm]`, `[spera-eeg]`, `[neuralace-eeg]`, `[universal-brain-base]`) pull only that family's dependencies.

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

| No. | Model | Family | Subfamily | EEG | MEG | iEEG | fMRI | fNIRS | Implemented | Inference-verified |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | biot-prest | braindecode | biot | Supported | - | - | - | - | eeg | eeg (MPS) |
| 2 | biot-shhs | braindecode | biot | Supported | - | - | - | - | eeg | eeg (MPS) |
| 3 | biot-six-datasets | braindecode | biot | Supported | - | - | - | - | eeg | eeg (MPS) |
| 4 | brainomni-base | braindecode | brainomni | Supported | - | - | - | - | eeg | eeg (MPS) |
| 5 | brainomni-tiny | braindecode | brainomni | Supported | - | - | - | - | eeg | eeg (MPS) |
| 6 | corteg-small | braindecode | corteg | - | - | Supported | - | - | ieeg | ieeg (MPS) |
| 7 | corteg-stanford-pooled | braindecode | corteg | - | - | Supported | - | - | ieeg | ieeg (MPS) |
| 8 | diver-01s-tiny | braindecode | diver1 | - | - | Supported | - | - | ieeg | ieeg (MPS) |
| 9 | diver-1s-small | braindecode | diver1 | - | - | Supported | - | - | ieeg | ieeg (MPS) |
| 10 | eegdino-medium | braindecode | eegdino | Supported | - | - | - | - | eeg | eeg (MPS) |
| 11 | eegdino-small | braindecode | eegdino | Supported | - | - | - | - | eeg | eeg (MPS) |
| 12 | geonirs-base | braindecode | geonirs | - | - | - | - | Supported | fnirs | fnirs (MPS) |
| 13 | geonirs-large | braindecode | geonirs | - | - | - | - | Supported | fnirs | fnirs (MPS) |
| 14 | mvpformer-m-pretrained | braindecode | mvpformer | - | - | Supported | - | - | ieeg | ieeg (MPS) |
| 15 | mvpformer-m-swec | braindecode | mvpformer | - | - | Supported | - | - | ieeg | ieeg (MPS) |
| 16 | mvpformer-s | braindecode | mvpformer | - | - | Supported | - | - | ieeg | ieeg (MPS) |
| 17 | mvpformer-s-fnusa | braindecode | mvpformer | - | - | Supported | - | - | ieeg | ieeg (MPS) |
| 18 | mvpformer-s-mayo | braindecode | mvpformer | - | - | Supported | - | - | ieeg | ieeg (MPS) |
| 19 | mvpformer-s-swec | braindecode | mvpformer | - | - | Supported | - | - | ieeg | ieeg (MPS) |
| 20 | samba-100s | braindecode | samba | Supported | - | - | - | - | eeg | eeg (MPS) |
| 21 | samba-2s | braindecode | samba | Supported | - | - | - | - | eeg | eeg (MPS) |
| 22 | signal-jepa | braindecode | signaljepa | Supported | - | - | - | - | eeg | eeg (MPS) |
| 23 | signal-jepa-without-chans | braindecode | signaljepa | Supported | - | - | - | - | eeg | eeg (MPS) |
| 24 | signaljepa-contextual | braindecode | signaljepa | Supported | - | - | - | - | eeg | eeg (MPS) |
| 25 | signaljepa-postlocal | braindecode | signaljepa | Supported | - | - | - | - | eeg | eeg (MPS) |
| 26 | signaljepa-prelocal | braindecode | signaljepa | Supported | - | - | - | - | eeg | eeg (MPS) |
| 27 | signaljepa-pretrained | braindecode | signaljepa | Supported | - | - | - | - | eeg | eeg (MPS) |
| 28 | steegformer-base | braindecode | steegformer | Supported | - | - | - | - | eeg | eeg (MPS) |
| 29 | steegformer-large | braindecode | steegformer | Supported | - | - | - | - | eeg | eeg (MPS) |
| 30 | steegformer-largev2 | braindecode | steegformer | Supported | - | - | - | - | eeg | eeg (MPS) |
| 31 | steegformer-small | braindecode | steegformer | Supported | - | - | - | - | eeg | eeg (MPS) |
| 32 | bbl | braindecode | - | - | Supported | - | - | - | meg | meg (MPS) |
| 33 | bendr | braindecode | - | Supported | - | - | - | - | eeg | eeg (MPS) |
| 34 | brainbert | braindecode | - | - | - | Supported | - | - | ieeg | ieeg (MPS) |
| 35 | braintokenizer | braindecode | - | Supported | - | - | - | - | eeg | eeg (MPS) |
| 36 | brant | braindecode | - | - | - | Supported | - | - | ieeg | ieeg (MPS) |
| 37 | cbramod | braindecode | - | Supported | - | - | - | - | eeg | eeg (MPS) |
| 38 | codebrain | braindecode | - | Supported | - | - | - | - | eeg | eeg (MPS) |
| 39 | duin | braindecode | - | - | - | Supported | - | - | ieeg | ieeg (MPS) |
| 40 | eegpt | braindecode | - | Supported | - | - | - | - | eeg | eeg (MPS) |
| 41 | epint | braindecode | - | Supported | - | - | - | - | eeg | eeg (MPS) |
| 42 | jungmae | braindecode | - | - | - | - | - | Supported | fnirs | fnirs (MPS) |
| 43 | labram | braindecode | - | Supported | - | - | - | - | eeg | eeg (MPS) |
| 44 | mapa | braindecode | - | - | - | Supported | - | - | ieeg | ieeg (MPS) |
| 45 | megxl | braindecode | - | - | Supported | - | - | - | meg | meg (MPS) |
| 46 | mirepnet | braindecode | - | Supported | - | - | - | - | eeg | eeg (MPS) |
| 47 | mtrenirs | braindecode | - | - | - | - | - | Supported | fnirs | fnirs (MPS) |
| 48 | neurorvq | braindecode | - | Supported | - | - | - | - | eeg | eeg (MPS) |
| 49 | pratibha2 | braindecode | - | Supported | - | - | - | - | eeg | eeg (MPS) |
| 50 | sleepfm | braindecode | - | Supported | - | - | - | - | eeg | eeg (MPS) |
| 51 | sleepfmstager | braindecode | - | Supported | - | - | - | - | eeg | eeg (MPS) |
| 52 | zuna | braindecode | - | Supported | - | - | - | - | eeg | eeg (MPS) |
| 53 | brainof | brainof | - | Supported | Supported | - | Supported | - | all three | eeg (MPS) |
| 54 | brainof-large | brainof | - | Supported | Supported | - | Supported | - | eeg (any channels -> 512-d) | MPS |
| 55 | eeg-vjepa-vit-b | eegvjepa | - | Supported | - | - | - | - | eeg (19-ch 10-20, 5-s frames x16) | MPS |
| 56 | eeg-vjepa-vit-m | eegvjepa | - | Supported | - | - | - | - | eeg (19-ch 10-20, 5-s frames x32) | MPS |
| 57 | universal-brain-base | facebook | - | Supported | Supported | Supported | Supported | Supported | all five | eeg (MPS) |
| 58 | universal-brain-small | facebook | - | Supported | Supported | Supported | Supported | Supported | all five | eeg (MPS) |
| 59 | universal-brain-tiny | facebook | - | Supported | Supported | Supported | Supported | Supported | all five | eeg (MPS) |
| 60 | universal-brain-xtiny | facebook | - | Supported | Supported | Supported | Supported | Supported | all five | eeg (MPS) |
| 61 | fbert-1m | fbert | - | - | - | - | Supported | - | fmri (450 ROIs -> 128-d) | MPS |
| 62 | fbert-8m | fbert | - | - | - | - | Supported | - | fmri (450 ROIs -> 384-d) | MPS |
| 63 | luna | luna | - | Supported | - | - | - | - | eeg | eeg (MPS) |
| 64 | luna-huge | luna | - | Supported | - | - | - | - | eeg (topology-agnostic, ~311M) | MPS |
| 65 | luna-large | luna | - | Supported | - | - | - | - | eeg (topology-agnostic, ~43M) | MPS |
| 66 | neuralace-codec | neuralace-eeg | - | Supported | - | - | - | - | eeg (41-site -> RVQ codes + 256-d latent) | MPS |
| 67 | neuralace-eeg | neuralace-eeg | - | Supported | - | - | - | - | eeg (any montage -> 41 sites) | MPS |
| 68 | neuralace-eeg-raw | neuralace-eeg | - | Supported | - | - | - | - | eeg (any montage -> 41 sites -> 768-d) | MPS |
| 69 | neurolm-b | neurolm | - | Supported | - | - | - | - | eeg (1-s channel segments -> 768-d tokens) | MPS |
| 70 | neurolm-l | neurolm | - | Supported | - | - | - | - | eeg (1-s channel segments -> 768-d tokens) | - |
| 71 | neurolm-xl | neurolm | - | Supported | - | - | - | - | eeg (1-s channel segments -> 768-d tokens) | - |
| 72 | brain-jepa | - | - | - | - | - | Supported | - | fmri (450 ROIs `.npy`) | MPS |
| 73 | braindit | - | - | - | - | - | Supported | - | fmri (424-ROI AA424 `.npy`) | MPS |
| 74 | braingfm | - | - | - | - | - | Supported | - | fmri (Schaefer-100 FC `.npy`) | MPS |
| 75 | brainlm | - | - | - | - | - | Supported | - | fmri (A424 parcels `.npy`) | fmri (MPS) |
| 76 | brainpro | - | - | Supported | - | - | - | - | eeg | MPS |
| 77 | brainsemantoks | - | - | - | - | - | Supported | - | fmri (457 ROIs `.npy`) | MPS |
| 78 | cortexmae | - | - | - | - | - | Supported | - | fmri (Schaefer-400 parcels `.npy`) | MPS |
| 79 | eeg-x | - | - | Supported | - | - | - | - | eeg | MPS |
| 80 | fmri-lm | - | - | - | - | - | Supported | - | fmri (450 ROIs `.npy`) | MPS |
| 81 | meggpt | - | - | - | Supported | - | - | - | meg (Glasser-52 parcels @250 Hz) | MPS |
| 82 | mendr | - | - | Supported | - | Supported | - | - | eeg (any ch <=128 @200 Hz -> 192-d/epoch) | MPS |
| 83 | neuro-gpt | - | - | Supported | - | - | - | - | eeg (22-ch fixed, 2-s chunks) | MPS |
| 84 | neurostorm | - | - | - | - | - | Supported | - | fmri (96x96x96 volume `.npy`) | MPS |
| 85 | omnifmri | - | - | - | - | - | Supported | - | fmri (96x96x96 volume `.npy`) | MPS |
| 86 | panluna | - | - | Supported | - | - | - | - | eeg (positions from names @256 Hz -> 256-d) | MPS |
| 87 | popt | - | - | - | - | Supported | - | - | ieeg (BrainBERT features -> population) | MPS |
| 88 | reve | - | - | Supported | - | - | - | - | eeg | eeg (MPS) |
| 89 | spera-eeg | - | - | Supported | - | - | - | - | eeg (any montage, 200 Hz) | MPS |
| 90 | spotr | - | - | Supported | - | Supported | - | - | eeg (<=128 ch @200 Hz -> 512-d CLS) | MPS |
| **Total** | **90 models** | - | - | **57** | **9** | **21** | **17** | **8** | - | 88 inference-verified (MPS) |

Verification is **per modality**, not per model. The `examples/models/single/` scripts run real inference on Apple Silicon MPS for exactly one modality per model (`eeg` for most, `ieeg` for brainbert/brant/mvpformer-_/duin/mapa, `fmri` for brainlm, `meg` for megxl/bbl, `fnirs` for jungmae/geonirs-base/geonirs-large/mtrenirs, `ieeg` for corteg-_/diver-_, `eeg` for signaljepa-contextual/postlocal/zuna/universal-brain-_). Other published modalities are implemented and covered by weight-free tests, but have not been inference-verified — for example, a verified Universal Brain EEG run does **not** imply its MEG, iEEG, fNIRS or fMRI paths are verified. BrainOmni publishes MEG upstream, but the v0.1 adapter implements EEG only. CPU and CUDA are supported by the device layer but not hardware-verified (see each manifest's `verification` section and `obrian show <model>`). Weight licences vary — check `obrian show <model>`; Universal Brain weights are CC BY-NC 4.0 (non-commercial). |

## Input formats

`.fif .edf .bdf .vhdr .snirf .nir .hdr` via MNE, `.npy/.npz` arrays with an optional `<file>.json` sidecar (`sampling_rate`, `modality`, `units`, `channel_names`, `channel_units`). fMRI currently means parcellated time series (BrainLM: A424 `.npy`); NIfTI/CIFTI ingestion is planned, not implemented. Missing or invalid sampling rates are rejected, never guessed.

## Repository layout

| Path | What it is | | `packages/libs/obrian` | `obrian` package + `obrian` CLI (uv project) | | `packages/landing` | Next.js 16 static-export site → GitHub Pages | | `packages/apps/desktop/qt` | OBrian Desktop — native PySide6/QML app: model catalogue, recording explorer, experiment runner | | `examples/models/` | Executed notebooks: `all.ipynb` compares all EEG models | | `examples/benchmark/` | Benchmark Lab notebooks: compare models on one recording (16:9 figure export) | | `docs/` | Requirements, features, architecture, API spec |

## Development

```bash
cd packages/libs/obrian
uv sync --extra dev
uv run pytest          # unit + adapter contract, no weights needed
uv run ruff check .

pnpm install   # JS workspace at repo root (packages/landing)
pnpm --filter @obrian/landing run typecheck
pnpm --filter @obrian/landing run lint
pnpm --filter @obrian/landing run build   # static export → out/
```

Real-checkpoint validation lives in the executed `examples/models/` scripts and notebooks — the per-model `.py` scripts also run on cpu+cuda in the manual `workers.yaml` workflow; run them locally on your hardware for MPS verification.

## License

MIT for the code. Model weights keep their own licences — check each manifest (`obrian show <model>`) before use.
