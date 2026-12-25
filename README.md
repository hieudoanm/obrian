# OBrian

[![CI](https://github.com/hieudoanm/obrian/actions/workflows/ci.yaml/badge.svg)](https://github.com/hieudoanm/obrian/actions/workflows/ci.yaml) [![PyPI](https://img.shields.io/pypi/v/obrian?logo=pypi&logoColor=white)](https://pypi.org/project/obrian/) [![Python ≥3.12](https://img.shields.io/badge/python-%E2%89%A53.12-blue?logo=python&logoColor=white)](packages/libs/obrian/pyproject.toml) [![models](https://img.shields.io/badge/models-90-orange)](packages/libs/obrian/src/obrian/manifests/) [![license](https://img.shields.io/badge/license-MIT-green)](LICENSE)

**OBrian — the omni runtime for open brain foundation models.**

A local-first runtime for pretrained brain foundation models — the Ollama experience for EEG, MEG, iEEG, fMRI and fNIRS. One CLI (`obrian`), one Python SDK and one local REST API to discover, install and run 90 published models on your own hardware. No cloud, no API keys, no account.

## Features

- **100 model adapters** — Universal Brain, Brain-OF, BrainOmni, BIOT, CBraMod, BENDR, LaBraM, REVE, LUNA, BrainBERT, Brant, BrainLM, EEGPT, CodeBrain, NeuroRVQ, EEG-DINO (small + medium), EpiNT, MIRepNet, BIOT-PREST, BIOT-SHHS, JungMAE (fNIRS), SleepFM, BrainOmni Tiny, four STEEGFormer variants, two Signal-JEPA, SleepFM Stager, Pratibha2, MEGXL (MEG), MVPFormer, DuIN and MAPA (iEEG), CORTEG, DIVER-1, MtReNIRS, ZUNA, GeoNIRS-Large, Signal-JEPA Contextual/PostLocal, CortexMAE, BrainGFM, Brain-Semantoks and fMRI-LM (fMRI), SPERA and Neuralace (EEG), MEG-GPT (MEG source-space parcels), PopT (iEEG), EEG-VJEPA ViT-M/ViT-B, Neuro-GPT, NeuroLM-B/L/XL, F-BERT-1M/8M, Brain-OF Large, SPOTR, LUNA Large/Huge, MENDR, Neuralace raw/codec, PanLUNA, BrainPro and EEG-X plus its STEW/DREAMER/TUEV task variants (EEG), NeuroSTORM, Omni-fMRI, BrainDiT and Brain-JEPA (fMRI volumes/ROI series), the Universal Brain XTiny/Tiny/Small sizes, BaRISTA coords (iEEG), REVE Small/Large, LaBraM (braindecode weights) and three additional CortexMAE parcellation/seed checkpoints — each wrapping the upstream implementation with its real preprocessing contract.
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
| 1 | barista-coords | braindecode | barista | - | - | Supported | - | - | ieeg | - |
| 2 | biot-prest | braindecode | biot | Supported | - | - | - | - | eeg | eeg (MPS) |
| 3 | biot-shhs | braindecode | biot | Supported | - | - | - | - | eeg | eeg (MPS) |
| 4 | biot-six-datasets | braindecode | biot | Supported | - | - | - | - | eeg | eeg (MPS) |
| 5 | brainomni-base | braindecode | brainomni | Supported | - | - | - | - | eeg | eeg (MPS) |
| 6 | brainomni-tiny | braindecode | brainomni | Supported | - | - | - | - | eeg | eeg (MPS) |
| 7 | corteg-small | braindecode | corteg | - | - | Supported | - | - | ieeg | ieeg (MPS) |
| 8 | corteg-stanford-pooled | braindecode | corteg | - | - | Supported | - | - | ieeg | ieeg (MPS) |
| 9 | diver-01s-tiny | braindecode | diver1 | - | - | Supported | - | - | ieeg | ieeg (MPS) |
| 10 | diver-1s-small | braindecode | diver1 | - | - | Supported | - | - | ieeg | ieeg (MPS) |
| 11 | eegdino-medium | braindecode | eegdino | Supported | - | - | - | - | eeg | eeg (MPS) |
| 12 | eegdino-small | braindecode | eegdino | Supported | - | - | - | - | eeg | eeg (MPS) |
| 13 | geonirs-base | braindecode | geonirs | - | - | - | - | Supported | fnirs | fnirs (MPS) |
| 14 | geonirs-large | braindecode | geonirs | - | - | - | - | Supported | fnirs | fnirs (MPS) |
| 15 | mvpformer-m-pretrained | braindecode | mvpformer | - | - | Supported | - | - | ieeg | ieeg (MPS) |
| 16 | mvpformer-m-swec | braindecode | mvpformer | - | - | Supported | - | - | ieeg | ieeg (MPS) |
| 17 | mvpformer-s | braindecode | mvpformer | - | - | Supported | - | - | ieeg | ieeg (MPS) |
| 18 | mvpformer-s-fnusa | braindecode | mvpformer | - | - | Supported | - | - | ieeg | ieeg (MPS) |
| 19 | mvpformer-s-mayo | braindecode | mvpformer | - | - | Supported | - | - | ieeg | ieeg (MPS) |
| 20 | mvpformer-s-swec | braindecode | mvpformer | - | - | Supported | - | - | ieeg | ieeg (MPS) |
| 21 | samba-100s | braindecode | samba | Supported | - | - | - | - | eeg | eeg (MPS) |
| 22 | samba-2s | braindecode | samba | Supported | - | - | - | - | eeg | eeg (MPS) |
| 23 | signal-jepa | braindecode | signaljepa | Supported | - | - | - | - | eeg | eeg (MPS) |
| 24 | signal-jepa-without-chans | braindecode | signaljepa | Supported | - | - | - | - | eeg | eeg (MPS) |
| 25 | signaljepa-contextual | braindecode | signaljepa | Supported | - | - | - | - | eeg | eeg (MPS) |
| 26 | signaljepa-postlocal | braindecode | signaljepa | Supported | - | - | - | - | eeg | eeg (MPS) |
| 27 | signaljepa-prelocal | braindecode | signaljepa | Supported | - | - | - | - | eeg | eeg (MPS) |
| 28 | signaljepa-pretrained | braindecode | signaljepa | Supported | - | - | - | - | eeg | eeg (MPS) |
| 29 | steegformer-base | braindecode | steegformer | Supported | - | - | - | - | eeg | eeg (MPS) |
| 30 | steegformer-large | braindecode | steegformer | Supported | - | - | - | - | eeg | eeg (MPS) |
| 31 | steegformer-largev2 | braindecode | steegformer | Supported | - | - | - | - | eeg | eeg (MPS) |
| 32 | steegformer-small | braindecode | steegformer | Supported | - | - | - | - | eeg | eeg (MPS) |
| 33 | bbl | braindecode | - | - | Supported | - | - | - | meg | meg (MPS) |
| 34 | bendr | braindecode | - | Supported | - | - | - | - | eeg | eeg (MPS) |
| 35 | brainbert | braindecode | - | - | - | Supported | - | - | ieeg | ieeg (MPS) |
| 36 | braintokenizer | braindecode | - | Supported | - | - | - | - | eeg | eeg (MPS) |
| 37 | brant | braindecode | - | - | - | Supported | - | - | ieeg | ieeg (MPS) |
| 38 | cbramod | braindecode | - | Supported | - | - | - | - | eeg | eeg (MPS) |
| 39 | codebrain | braindecode | - | Supported | - | - | - | - | eeg | eeg (MPS) |
| 40 | duin | braindecode | - | - | - | Supported | - | - | ieeg | ieeg (MPS) |
| 41 | eegpt | braindecode | - | Supported | - | - | - | - | eeg | eeg (MPS) |
| 42 | epint | braindecode | - | Supported | - | - | - | - | eeg | eeg (MPS) |
| 43 | jungmae | braindecode | - | - | - | - | - | Supported | fnirs | fnirs (MPS) |
| 44 | labram | braindecode | - | Supported | - | - | - | - | eeg | eeg (MPS) |
| 45 | labram-braindecode | braindecode | labram | Supported | - | - | - | - | eeg | - |
| 46 | mapa | braindecode | - | - | - | Supported | - | - | ieeg | ieeg (MPS) |
| 47 | megxl | braindecode | - | - | Supported | - | - | - | meg | meg (MPS) |
| 48 | mirepnet | braindecode | - | Supported | - | - | - | - | eeg | eeg (MPS) |
| 49 | mtrenirs | braindecode | - | - | - | - | - | Supported | fnirs | fnirs (MPS) |
| 50 | neurorvq | braindecode | - | Supported | - | - | - | - | eeg | eeg (MPS) |
| 51 | pratibha2 | braindecode | - | Supported | - | - | - | - | eeg | eeg (MPS) |
| 52 | sleepfm | braindecode | - | Supported | - | - | - | - | eeg | eeg (MPS) |
| 53 | sleepfmstager | braindecode | - | Supported | - | - | - | - | eeg | eeg (MPS) |
| 54 | zuna | braindecode | - | Supported | - | - | - | - | eeg | eeg (MPS) |
| 55 | brainof | brainof | - | Supported | Supported | - | Supported | - | all three | eeg (MPS) |
| 56 | brainof-large | brainof | - | Supported | Supported | - | Supported | - | eeg (any channels -> 512-d) | MPS |
| 57 | eeg-vjepa-vit-b | eegvjepa | - | Supported | - | - | - | - | eeg (19-ch 10-20, 5-s frames x16) | MPS |
| 58 | eeg-vjepa-vit-m | eegvjepa | - | Supported | - | - | - | - | eeg (19-ch 10-20, 5-s frames x32) | MPS |
| 59 | universal-brain-base | facebook | - | Supported | Supported | Supported | Supported | Supported | all five | eeg (MPS) |
| 60 | universal-brain-small | facebook | - | Supported | Supported | Supported | Supported | Supported | all five | eeg (MPS) |
| 61 | universal-brain-tiny | facebook | - | Supported | Supported | Supported | Supported | Supported | all five | eeg (MPS) |
| 62 | universal-brain-xtiny | facebook | - | Supported | Supported | Supported | Supported | Supported | all five | eeg (MPS) |
| 63 | fbert-1m | fbert | - | - | - | - | Supported | - | fmri (450 ROIs -> 128-d) | MPS |
| 64 | fbert-8m | fbert | - | - | - | - | Supported | - | fmri (450 ROIs -> 384-d) | MPS |
| 65 | luna | luna | - | Supported | - | - | - | - | eeg | eeg (MPS) |
| 66 | luna-huge | luna | - | Supported | - | - | - | - | eeg (topology-agnostic, ~311M) | MPS |
| 67 | luna-large | luna | - | Supported | - | - | - | - | eeg (topology-agnostic, ~43M) | MPS |
| 68 | neuralace-codec | neuralace-eeg | - | Supported | - | - | - | - | eeg (41-site -> RVQ codes + 256-d latent) | MPS |
| 69 | neuralace-eeg | neuralace-eeg | - | Supported | - | - | - | - | eeg (any montage -> 41 sites) | MPS |
| 70 | neuralace-eeg-raw | neuralace-eeg | - | Supported | - | - | - | - | eeg (any montage -> 41 sites -> 768-d) | MPS |
| 71 | neurolm-b | neurolm | - | Supported | - | - | - | - | eeg (1-s channel segments -> 768-d tokens) | MPS |
| 72 | neurolm-l | neurolm | - | Supported | - | - | - | - | eeg (1-s channel segments -> 768-d tokens) | - |
| 73 | neurolm-xl | neurolm | - | Supported | - | - | - | - | eeg (1-s channel segments -> 768-d tokens) | - |
| 74 | brain-jepa | - | - | - | - | - | Supported | - | fmri (450 ROIs `.npy`) | MPS |
| 75 | braindit | - | - | - | - | - | Supported | - | fmri (424-ROI AA424 `.npy`) | MPS |
| 76 | braingfm | - | - | - | - | - | Supported | - | fmri (Schaefer-100 FC `.npy`) | MPS |
| 77 | brainlm | - | - | - | - | - | Supported | - | fmri (A424 parcels `.npy`) | fmri (MPS) |
| 78 | brainpro | - | - | Supported | - | - | - | - | eeg | MPS |
| 79 | brainsemantoks | - | - | - | - | - | Supported | - | fmri (457 ROIs `.npy`) | MPS |
| 80 | cortexmae | - | - | - | - | - | Supported | - | fmri (Schaefer-400 parcels `.npy`) | MPS |
| 81 | cortexmae-a424 | - | - | - | - | - | Supported | - | fmri (A424 parcels `.npy`) | - |
| 82 | cortexmae-schaefer1000 | - | - | - | - | - | Supported | - | fmri (Schaefer-1000 parcels `.npy`) | - |
| 83 | cortexmae-schaefer400-seed2 | - | - | - | - | - | Supported | - | fmri (Schaefer-400 parcels `.npy`) | - |
| 84 | eeg-x | - | - | Supported | - | - | - | - | eeg | MPS |
| 85 | eeg-x-dreamer | - | - | Supported | - | - | - | - | eeg | - |
| 86 | eeg-x-stew | - | - | Supported | - | - | - | - | eeg | - |
| 87 | eeg-x-tuev | - | - | Supported | - | - | - | - | eeg | - |
| 88 | fmri-lm | - | - | - | - | - | Supported | - | fmri (450 ROIs `.npy`) | MPS |
| 89 | meggpt | - | - | - | Supported | - | - | - | meg (Glasser-52 parcels @250 Hz) | MPS |
| 90 | mendr | - | - | Supported | - | Supported | - | - | eeg (any ch <=128 @200 Hz -> 192-d/epoch) | MPS |
| 91 | neuro-gpt | - | - | Supported | - | - | - | - | eeg (22-ch fixed, 2-s chunks) | MPS |
| 92 | neurostorm | - | - | - | - | - | Supported | - | fmri (96x96x96 volume `.npy`) | MPS |
| 93 | omnifmri | - | - | - | - | - | Supported | - | fmri (96x96x96 volume `.npy`) | MPS |
| 94 | panluna | - | - | Supported | - | - | - | - | eeg (positions from names @256 Hz -> 256-d) | MPS |
| 95 | popt | - | - | - | - | Supported | - | - | ieeg (BrainBERT features -> population) | MPS |
| 96 | reve | - | - | Supported | - | - | - | - | eeg | eeg (MPS) |
| 97 | reve-large | - | - | Supported | - | - | - | - | eeg | - |
| 98 | reve-small | - | - | Supported | - | - | - | - | eeg | - |
| 99 | spera-eeg | - | - | Supported | - | - | - | - | eeg (any montage, 200 Hz) | MPS |
| 100 | spotr | - | - | Supported | - | Supported | - | - | eeg (<=128 ch @200 Hz -> 512-d CLS) | MPS |
| **Total** | **100 models** | - | - | **63** | **9** | **22** | **20** | **8** | - | 88 inference-verified (MPS) |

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
