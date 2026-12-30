# OBrian

[![CI](https://github.com/hieudoanm/obrian/actions/workflows/ci.yaml/badge.svg)](https://github.com/hieudoanm/obrian/actions/workflows/ci.yaml)
[![PyPI](https://img.shields.io/pypi/v/obrian?logo=pypi&logoColor=white)](https://pypi.org/project/obrian/)
[![Python ≥3.12](https://img.shields.io/badge/python-%E2%89%A53.12-blue?logo=python&logoColor=white)](packages/libs/obrian/pyproject.toml)
[![models](https://img.shields.io/badge/models-155-orange)](packages/libs/obrian/src/obrian/manifests/)
[![license](https://img.shields.io/badge/license-MIT-green)](LICENSE)

**OBrian — the omni runtime for open brain foundation models.**

A local-first runtime for pretrained brain foundation models — the Ollama
experience for EEG, MEG, iEEG, fMRI and fNIRS. One CLI (`obrian`), one Python
SDK and one local REST API to discover, install and run 155 published models on
your own hardware. No cloud, no API keys, no account.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="packages/apps/cross/qt/e2e/screenshots/dark/demo.gif">
    <img alt="OBrian Desktop — browsing the 155-model catalogue, recordings and workbench" src="packages/apps/cross/qt/e2e/screenshots/light/demo.gif" width="800">
  </picture>
</p>

## Features

- **155 model adapters** — each wrapping the upstream implementation with its
  real preprocessing contract. The registry spans:
  - **EEG (105)** — braindecode family (BIOT, CBraMod, BENDR, LaBraM, REVE,
    EEGPT, EEG-DINO, Signal-JEPA, SteeGFormer, SAMBA, …), Universal Brain,
    Brain-OF, BrainOmni, LUNA, NeuroLM, MENDR, PanLUNA, EEG-VJEPA, LEAF,
    OmniEEG, LingSante-Pulse, MANAS-1, LEGEND, EEGMamba, Mantis, PhysioWave-T,
    HEAR, LuMamba and S-CEReBrO.
  - **MEG (9)** — MEGXL, BBL, MEG-GPT and multi-modal Universal Brain/Brain-OF
    variants.
  - **iEEG (22)** — MVPFormer family, BrainBERT, Brant, CORTEG, DIVER-1, DuIN,
    MAPA, PopT, SPOTR, BaRISTA.
  - **fMRI (33)** — BrainLM, CortexMAE, BrainGFM, Brain-Semantoks, fMRI-LM,
    F-BERT, BrainDiT, Brain-JEPA, BrainMass, BrainSymphony, BrainHarmony,
    MnemoDyn, NeuroSTORM, Omni-fMRI, SwiFT, NeuroMamba and TABLeT.
  - **fNIRS (8)** — GeoNIRS, MtReNIRS, JungMAE and multi-modal variants.

  The full table with per-model input contracts and verification status is in
  [Models](#models) below; `obrian search` is the authoritative catalogue.

- **Scientific provenance** — every inference records:
  - original vs actual sampling rate and the resampling method;
  - scaling/normalisation, channel selection and order, windowing, discarded
    samples;
  - requested vs actual device, model and checkpoint revision, SHA-256
    checkpoint hashes.
- **Honest device reporting** — `cpu`, Apple Silicon `mps` and `cuda[:N]`;
  provenance reports the device the model parameters actually live on, never a
  claimed one.
- **Transactional installs** — checkpoints download into a temp dir under a
  per-model lock and commit atomically; pinned upstream revisions and pull-time
  checksums are recorded. Failed pulls leave nothing behind.
- **Local REST API + SDK** — FastAPI server (localhost by default, opt-in remote
  bind with mandatory API key) and a thin `BrainClient`.
- **fNIRS done right** — per-channel units distinguish optical density (OD) from
  haemoglobin concentration (M); MEG keeps magnetometer/gradiometer geometry;
  iEEG is not confused with EEG.
- **OBrian Desktop** — a native PySide6/QML app (`packages/apps/cross/qt`) on
  the same `obrian` SDK:
  - model catalogue with install/load/compatibility;
  - recording explorer — library, signal viewer, annotations, spatial layout,
    comparison, derived exports;
  - preprocessing workbench, benchmark lab and guided experiment runner;
  - `.obrian` result browser.

## Install

OBrian is published on [PyPI](https://pypi.org/project/obrian/) — install with
`uv` or `pip`.

```bash
uv tool install 'obrian[models,hf,serve]'
```

Or from a source checkout: `cd packages/libs/obrian && uv sync --extra dev`.

Extras:

- Core: `[hf]` Hugging Face downloads · `[models]` torch + MNE + SciPy ·
  `[serve]` FastAPI/uvicorn · `[sdk]` httpx client · `[benchmark]` Benchmark
  Lab.
- Data: `[nifti]` NIfTI/CIFTI ingestion · `[parcellate]` atlas parcellation.
- Model families — each pulls only that family's dependencies: `[braindecode]`,
  `[tfm-tokenizer]`, `[brainof]`, `[brainlm]`, `[cortexmae]`, `[braingfm]`,
  `[brainsemantoks]`, `[fmri-lm]`, `[spera-eeg]`, `[neuralace-eeg]`,
  `[universal-brain]`, `[manas1]`, `[legend]`, `[eegmamba]`, `[singlem]`,
  `[mantis]`, `[labram-at-scale]`, `[physiowave-t]`, `[leaf]`,
  `[lingsante-pulse]`, `[omni-eeg]`, `[hear]`, `[brainmass]`, `[braincodes]`,
  `[brainsymphony]`, `[swift]`, `[neuromamba]`, `[denolem]`, `[mind-eeg]`,
  `[mnemodyn]`, `[lead]`, `[eegdm]`, `[brainharmony]`, `[lumamba]`,
  `[scerebro]`, `[tablet]`.

## Quickstart

```bash
obrian search                        # browse the registry
obrian pull biot-six-datasets                     # download checkpoint (fingerprints recorded)
obrian run biot-six-datasets --input rec.fif --modality eeg \
    --output emb.npz --metadata provenance.json
obrian ps                            # models loaded by live processes
obrian serve --port 11435            # REST API on 127.0.0.1
obrian stream biot-six-datasets --type EEG --outlet   # live LSL in, embeddings out
obrian probe biot-six-datasets --labels trials.csv    # downstream linear probe
obrian leaderboard --labels trials.csv --models biot-six-datasets,eegnetv4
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

## OBrian Desktop

A native PySide6/QML app (`packages/apps/cross/qt`) on the same SDK — model
catalogue with install/load/compatibility, recording explorer (signal viewer,
annotations, spatial layout, comparison), preprocessing workbench, benchmark
lab, visualization studio and guided experiment runner:

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="packages/apps/cross/qt/e2e/screenshots/dark/01-models.png">
    <img alt="OBrian Desktop model catalogue — 155 brain foundation models with modality filters and verification status" src="packages/apps/cross/qt/e2e/screenshots/light/01-models.png" width="800">
  </picture>
</p>

| Recording explorer                                                                                                                                                                                                                                                                         | Preprocessing workbench                                                                                                                                                                                                                            |
| ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| <picture><source media="(prefers-color-scheme: dark)" srcset="packages/apps/cross/qt/e2e/screenshots/dark/02-recordings.png"><img alt="Recording explorer — signal viewer, annotations and spatial layout" src="packages/apps/cross/qt/e2e/screenshots/light/02-recordings.png"></picture> | <picture><source media="(prefers-color-scheme: dark)" srcset="packages/apps/cross/qt/e2e/screenshots/dark/04-workbench.png"><img alt="Preprocessing workbench" src="packages/apps/cross/qt/e2e/screenshots/light/04-workbench.png"></picture>      |
| **Benchmark lab**                                                                                                                                                                                                                                                                          | **Guided experiments**                                                                                                                                                                                                                             |
| <picture><source media="(prefers-color-scheme: dark)" srcset="packages/apps/cross/qt/e2e/screenshots/dark/05-bench.png"><img alt="Benchmark lab" src="packages/apps/cross/qt/e2e/screenshots/light/05-bench.png"></picture>                                                                | <picture><source media="(prefers-color-scheme: dark)" srcset="packages/apps/cross/qt/e2e/screenshots/dark/08-experiments.png"><img alt="Guided experiment runner" src="packages/apps/cross/qt/e2e/screenshots/light/08-experiments.png"></picture> |

## Models

| No.       | Model                          | Family        | Subfamily     | EEG       | MEG       | iEEG      | fMRI      | fNIRS     | Implemented                                 | Inference-verified           |
| --------- | ------------------------------ | ------------- | ------------- | --------- | --------- | --------- | --------- | --------- | ------------------------------------------- | ---------------------------- |
| 1         | axon                           | braindecode   | -             | Supported | -         | -         | -         | -         | eeg                                         | -                            |
| 2         | barista-coords                 | braindecode   | barista       | -         | -         | Supported | -         | -         | ieeg                                        | -                            |
| 3         | biot-prest                     | braindecode   | biot          | Supported | -         | -         | -         | -         | eeg                                         | eeg (MPS)                    |
| 4         | biot-shhs                      | braindecode   | biot          | Supported | -         | -         | -         | -         | eeg                                         | eeg (MPS)                    |
| 5         | biot-six-datasets              | braindecode   | biot          | Supported | -         | -         | -         | -         | eeg                                         | eeg (MPS)                    |
| 6         | brainomni-base                 | braindecode   | brainomni     | Supported | -         | -         | -         | -         | eeg                                         | eeg (MPS)                    |
| 7         | brainomni-tiny                 | braindecode   | brainomni     | Supported | -         | -         | -         | -         | eeg                                         | eeg (MPS)                    |
| 8         | corteg-small                   | braindecode   | corteg        | -         | -         | Supported | -         | -         | ieeg                                        | ieeg (MPS)                   |
| 9         | corteg-stanford-pooled         | braindecode   | corteg        | -         | -         | Supported | -         | -         | ieeg                                        | ieeg (MPS)                   |
| 10        | diver-01s-tiny                 | braindecode   | diver1        | -         | -         | Supported | -         | -         | ieeg                                        | ieeg (MPS)                   |
| 11        | diver-1s-small                 | braindecode   | diver1        | -         | -         | Supported | -         | -         | ieeg                                        | ieeg (MPS)                   |
| 12        | eegdino-medium                 | braindecode   | eegdino       | Supported | -         | -         | -         | -         | eeg                                         | eeg (MPS)                    |
| 13        | eegdino-small                  | braindecode   | eegdino       | Supported | -         | -         | -         | -         | eeg                                         | eeg (MPS)                    |
| 14        | geonirs-base                   | braindecode   | geonirs       | -         | -         | -         | -         | Supported | fnirs                                       | fnirs (MPS)                  |
| 15        | geonirs-large                  | braindecode   | geonirs       | -         | -         | -         | -         | Supported | fnirs                                       | fnirs (MPS)                  |
| 16        | mvpformer-m-pretrained         | braindecode   | mvpformer     | -         | -         | Supported | -         | -         | ieeg                                        | ieeg (MPS)                   |
| 17        | mvpformer-m-swec               | braindecode   | mvpformer     | -         | -         | Supported | -         | -         | ieeg                                        | ieeg (MPS)                   |
| 18        | mvpformer-s                    | braindecode   | mvpformer     | -         | -         | Supported | -         | -         | ieeg                                        | ieeg (MPS)                   |
| 19        | mvpformer-s-fnusa              | braindecode   | mvpformer     | -         | -         | Supported | -         | -         | ieeg                                        | ieeg (MPS)                   |
| 20        | mvpformer-s-mayo               | braindecode   | mvpformer     | -         | -         | Supported | -         | -         | ieeg                                        | ieeg (MPS)                   |
| 21        | mvpformer-s-swec               | braindecode   | mvpformer     | -         | -         | Supported | -         | -         | ieeg                                        | ieeg (MPS)                   |
| 22        | samba-100s                     | braindecode   | samba         | Supported | -         | -         | -         | -         | eeg                                         | eeg (MPS)                    |
| 23        | samba-2s                       | braindecode   | samba         | Supported | -         | -         | -         | -         | eeg                                         | eeg (MPS)                    |
| 24        | signal-jepa                    | braindecode   | signaljepa    | Supported | -         | -         | -         | -         | eeg                                         | eeg (MPS)                    |
| 25        | signal-jepa-without-chans      | braindecode   | signaljepa    | Supported | -         | -         | -         | -         | eeg                                         | eeg (MPS)                    |
| 26        | signaljepa-contextual          | braindecode   | signaljepa    | Supported | -         | -         | -         | -         | eeg                                         | eeg (MPS)                    |
| 27        | signaljepa-postlocal           | braindecode   | signaljepa    | Supported | -         | -         | -         | -         | eeg                                         | eeg (MPS)                    |
| 28        | signaljepa-prelocal            | braindecode   | signaljepa    | Supported | -         | -         | -         | -         | eeg                                         | eeg (MPS)                    |
| 29        | signaljepa-pretrained          | braindecode   | signaljepa    | Supported | -         | -         | -         | -         | eeg                                         | eeg (MPS)                    |
| 30        | steegformer-base               | braindecode   | steegformer   | Supported | -         | -         | -         | -         | eeg                                         | eeg (MPS)                    |
| 31        | steegformer-large              | braindecode   | steegformer   | Supported | -         | -         | -         | -         | eeg                                         | eeg (MPS)                    |
| 32        | steegformer-largev2            | braindecode   | steegformer   | Supported | -         | -         | -         | -         | eeg                                         | eeg (MPS)                    |
| 33        | steegformer-small              | braindecode   | steegformer   | Supported | -         | -         | -         | -         | eeg                                         | eeg (MPS)                    |
| 34        | bbl                            | braindecode   | -             | -         | Supported | -         | -         | -         | meg                                         | meg (MPS)                    |
| 35        | bendr                          | braindecode   | -             | Supported | -         | -         | -         | -         | eeg                                         | eeg (MPS)                    |
| 36        | brainbert                      | braindecode   | -             | -         | -         | Supported | -         | -         | ieeg                                        | ieeg (MPS)                   |
| 37        | braintokenizer                 | braindecode   | -             | Supported | -         | -         | -         | -         | eeg                                         | eeg (MPS)                    |
| 38        | brant                          | braindecode   | -             | -         | -         | Supported | -         | -         | ieeg                                        | ieeg (MPS)                   |
| 39        | cbramod                        | braindecode   | -             | Supported | -         | -         | -         | -         | eeg                                         | eeg (MPS)                    |
| 40        | codebrain                      | braindecode   | -             | Supported | -         | -         | -         | -         | eeg                                         | eeg (MPS)                    |
| 41        | duin                           | braindecode   | -             | -         | -         | Supported | -         | -         | ieeg                                        | ieeg (MPS)                   |
| 42        | eegpt                          | braindecode   | -             | Supported | -         | -         | -         | -         | eeg                                         | eeg (MPS)                    |
| 43        | epint                          | braindecode   | -             | Supported | -         | -         | -         | -         | eeg                                         | eeg (MPS)                    |
| 44        | jungmae                        | braindecode   | -             | -         | -         | -         | -         | Supported | fnirs                                       | fnirs (MPS)                  |
| 45        | labram                         | braindecode   | -             | Supported | -         | -         | -         | -         | eeg                                         | eeg (MPS)                    |
| 46        | labram-braindecode             | braindecode   | labram        | Supported | -         | -         | -         | -         | eeg                                         | -                            |
| 47        | mapa                           | braindecode   | -             | -         | -         | Supported | -         | -         | ieeg                                        | ieeg (MPS)                   |
| 48        | megxl                          | braindecode   | -             | -         | Supported | -         | -         | -         | meg                                         | meg (MPS)                    |
| 49        | mirepnet                       | braindecode   | -             | Supported | -         | -         | -         | -         | eeg                                         | eeg (MPS)                    |
| 50        | mtrenirs                       | braindecode   | -             | -         | -         | -         | -         | Supported | fnirs                                       | fnirs (MPS)                  |
| 51        | neurorvq                       | braindecode   | -             | Supported | -         | -         | -         | -         | eeg                                         | eeg (MPS)                    |
| 52        | pratibha2                      | braindecode   | -             | Supported | -         | -         | -         | -         | eeg                                         | eeg (MPS)                    |
| 53        | sleepfm                        | braindecode   | -             | Supported | -         | -         | -         | -         | eeg                                         | eeg (MPS)                    |
| 54        | sleepfmstager                  | braindecode   | -             | Supported | -         | -         | -         | -         | eeg                                         | eeg (MPS)                    |
| 55        | tfm-tokenizer                  | braindecode   | tfm_tokenizer | Supported | -         | -         | -         | -         | eeg                                         | -                            |
| 56        | zuna                           | braindecode   | -             | Supported | -         | -         | -         | -         | eeg                                         | eeg (MPS)                    |
| 57        | brainof                        | brainof       | -             | Supported | Supported | -         | Supported | -         | all three                                   | eeg (MPS)                    |
| 58        | brainof-large                  | brainof       | -             | Supported | Supported | -         | Supported | -         | eeg (any channels -> 512-d)                 | MPS                          |
| 59        | eeg-vjepa-vit-b                | eegvjepa      | -             | Supported | -         | -         | -         | -         | eeg (19-ch 10-20, 5-s frames x16)           | MPS                          |
| 60        | eeg-vjepa-vit-m                | eegvjepa      | -             | Supported | -         | -         | -         | -         | eeg (19-ch 10-20, 5-s frames x32)           | MPS                          |
| 61        | universal-brain-base           | facebook      | -             | Supported | Supported | Supported | Supported | Supported | all five                                    | eeg (MPS)                    |
| 62        | universal-brain-small          | facebook      | -             | Supported | Supported | Supported | Supported | Supported | all five                                    | eeg (MPS)                    |
| 63        | universal-brain-tiny           | facebook      | -             | Supported | Supported | Supported | Supported | Supported | all five                                    | eeg (MPS)                    |
| 64        | universal-brain-xtiny          | facebook      | -             | Supported | Supported | Supported | Supported | Supported | all five                                    | eeg (MPS)                    |
| 65        | fbert-1m                       | fbert         | -             | -         | -         | -         | Supported | -         | fmri (450 ROIs -> 128-d)                    | MPS                          |
| 66        | fbert-8m                       | fbert         | -             | -         | -         | -         | Supported | -         | fmri (450 ROIs -> 384-d)                    | MPS                          |
| 67        | luna                           | luna          | -             | Supported | -         | -         | -         | -         | eeg                                         | eeg (MPS)                    |
| 68        | luna-huge                      | luna          | -             | Supported | -         | -         | -         | -         | eeg (topology-agnostic, ~311M)              | MPS                          |
| 69        | luna-large                     | luna          | -             | Supported | -         | -         | -         | -         | eeg (topology-agnostic, ~43M)               | MPS                          |
| 70        | pratibha-1-medium              | manas1        | -             | Supported | -         | -         | -         | -         | eeg                                         | -                            |
| 71        | pratibha-1-small               | manas1        | -             | Supported | -         | -         | -         | -         | eeg                                         | -                            |
| 72        | neuralace-codec                | neuralace-eeg | -             | Supported | -         | -         | -         | -         | eeg (41-site -> RVQ codes + 256-d latent)   | MPS                          |
| 73        | neuralace-eeg                  | neuralace-eeg | -             | Supported | -         | -         | -         | -         | eeg (any montage -> 41 sites)               | MPS                          |
| 74        | neuralace-eeg-raw              | neuralace-eeg | -             | Supported | -         | -         | -         | -         | eeg (any montage -> 41 sites -> 768-d)      | MPS                          |
| 75        | neurolm-b                      | neurolm       | -             | Supported | -         | -         | -         | -         | eeg (1-s channel segments -> 768-d tokens)  | MPS                          |
| 76        | neurolm-l                      | neurolm       | -             | Supported | -         | -         | -         | -         | eeg (1-s channel segments -> 768-d tokens)  | -                            |
| 77        | neurolm-xl                     | neurolm       | -             | Supported | -         | -         | -         | -         | eeg (1-s channel segments -> 768-d tokens)  | -                            |
| 78        | physiowave-t                   | physiowave    | -             | Supported | -         | -         | -         | -         | eeg                                         | -                            |
| 79        | brain-jepa                     | -             | -             | -         | -         | -         | Supported | -         | fmri (450 ROIs `.npy`)                      | MPS                          |
| 80        | braindit                       | -             | -             | -         | -         | -         | Supported | -         | fmri (424-ROI AA424 `.npy`)                 | MPS                          |
| 81        | braingfm                       | -             | -             | -         | -         | -         | Supported | -         | fmri (Schaefer-100 FC `.npy`)               | MPS                          |
| 82        | brainlm                        | -             | -             | -         | -         | -         | Supported | -         | fmri (A424 parcels `.npy`)                  | fmri (MPS)                   |
| 83        | brainpro                       | -             | -             | Supported | -         | -         | -         | -         | eeg                                         | MPS                          |
| 84        | brainsemantoks                 | -             | -             | -         | -         | -         | Supported | -         | fmri (457 ROIs `.npy`)                      | MPS                          |
| 85        | cortexmae                      | -             | -             | -         | -         | -         | Supported | -         | fmri (Schaefer-400 parcels `.npy`)          | MPS                          |
| 86        | cortexmae-a424                 | -             | -             | -         | -         | -         | Supported | -         | fmri (A424 parcels `.npy`)                  | MPS                          |
| 87        | cortexmae-schaefer1000         | -             | -             | -         | -         | -         | Supported | -         | fmri (Schaefer-1000 parcels `.npy`)         | -                            |
| 88        | cortexmae-schaefer400-seed2    | -             | -             | -         | -         | -         | Supported | -         | fmri (Schaefer-400 parcels `.npy`)          | -                            |
| 89        | eeg-x                          | -             | -             | Supported | -         | -         | -         | -         | eeg                                         | MPS                          |
| 90        | eeg-x-dreamer                  | -             | -             | Supported | -         | -         | -         | -         | eeg                                         | -                            |
| 91        | eeg-x-stew                     | -             | -             | Supported | -         | -         | -         | -         | eeg                                         | -                            |
| 92        | eeg-x-tuev                     | -             | -             | Supported | -         | -         | -         | -         | eeg                                         | -                            |
| 93        | eegmamba                       | -             | -             | Supported | -         | -         | -         | -         | eeg                                         | -                            |
| 94        | fmri-lm                        | -             | -             | -         | -         | -         | Supported | -         | fmri (450 ROIs `.npy`)                      | MPS                          |
| 95        | labram-at-scale-atom-base      | -             | -             | Supported | -         | -         | -         | -         | eeg                                         | -                            |
| 96        | legend                         | -             | -             | Supported | -         | -         | -         | -         | eeg                                         | -                            |
| 97        | mantis-8m                      | -             | -             | Supported | -         | -         | -         | -         | eeg                                         | -                            |
| 98        | meggpt                         | -             | -             | -         | Supported | -         | -         | -         | meg (Glasser-52 parcels @250 Hz)            | MPS                          |
| 99        | mendr                          | -             | -             | Supported | -         | Supported | -         | -         | eeg (any ch <=128 @200 Hz -> 192-d/epoch)   | MPS                          |
| 100       | neuro-gpt                      | -             | -             | Supported | -         | -         | -         | -         | eeg (22-ch fixed, 2-s chunks)               | MPS                          |
| 101       | neurostorm                     | -             | -             | -         | -         | -         | Supported | -         | fmri (96x96x96 volume `.npy`)               | MPS                          |
| 102       | omnifmri                       | -             | -             | -         | -         | -         | Supported | -         | fmri (96x96x96 volume `.npy`)               | MPS                          |
| 103       | panluna                        | -             | -             | Supported | -         | -         | -         | -         | eeg (positions from names @256 Hz -> 256-d) | MPS                          |
| 104       | popt                           | -             | -             | -         | -         | Supported | -         | -         | ieeg (BrainBERT features -> population)     | MPS                          |
| 105       | reve                           | -             | -             | Supported | -         | -         | -         | -         | eeg                                         | eeg (MPS)                    |
| 106       | reve-large                     | -             | -             | Supported | -         | -         | -         | -         | eeg                                         | MPS                          |
| 107       | reve-small                     | -             | -             | Supported | -         | -         | -         | -         | eeg                                         | MPS                          |
| 108       | singlem                        | -             | -             | Supported | -         | -         | -         | -         | eeg                                         | -                            |
| 109       | spera-eeg                      | -             | -             | Supported | -         | -         | -         | -         | eeg (any montage, 200 Hz)                   | MPS                          |
| 110       | spotr                          | -             | -             | Supported | -         | Supported | -         | -         | eeg (<=128 ch @200 Hz -> 512-d CLS)         | MPS                          |
| 111       | leaf                           | -             | -             | Supported | -         | -         | -         | -         | eeg                                         | -                            |
| 112       | lingsante-pulse                | -             | -             | Supported | -         | -         | -         | -         | eeg                                         | -                            |
| 113       | omni-eeg                       | -             | -             | Supported | -         | -         | -         | -         | eeg                                         | -                            |
| 114       | eeg-fm-masking-mae-r9cm-l2     | braindecode   | guetschel2026 | Supported | -         | -         | -         | -         | eeg                                         | -                            |
| 115       | eeg-fm-masking-jepa-r9cm-l2    | braindecode   | guetschel2026 | Supported | -         | -         | -         | -         | eeg                                         | -                            |
| 116       | eeg-fm-masking-mae-r6cm-l2     | braindecode   | guetschel2026 | Supported | -         | -         | -         | -         | eeg                                         | -                            |
| 117       | eeg-fm-masking-jepa-r6cm-l2    | braindecode   | guetschel2026 | Supported | -         | -         | -         | -         | eeg                                         | -                            |
| 118       | eeg-fm-masking-mae-r12cm-l2    | braindecode   | guetschel2026 | Supported | -         | -         | -         | -         | eeg                                         | -                            |
| 119       | eeg-fm-masking-jepa-r12cm-l2   | braindecode   | guetschel2026 | Supported | -         | -         | -         | -         | eeg                                         | -                            |
| 120       | eeg-fm-masking-mae-r9cm-l4     | braindecode   | guetschel2026 | Supported | -         | -         | -         | -         | eeg                                         | -                            |
| 121       | labram-at-scale-atom-large     | -             | -             | Supported | -         | -         | -         | -         | eeg                                         | -                            |
| 122       | labram-at-scale-atom-huge      | -             | -             | Supported | -         | -         | -         | -         | eeg                                         | -                            |
| 123       | labram-at-scale-molecule-base  | -             | -             | Supported | -         | -         | -         | -         | eeg                                         | -                            |
| 124       | labram-at-scale-molecule-large | -             | -             | Supported | -         | -         | -         | -         | eeg                                         | -                            |
| 125       | labram-at-scale-molecule-huge  | -             | -             | Supported | -         | -         | -         | -         | eeg                                         | -                            |
| 126       | labram-at-scale-quark-base     | -             | -             | Supported | -         | -         | -         | -         | eeg                                         | -                            |
| 127       | labram-at-scale-quark-large    | -             | -             | Supported | -         | -         | -         | -         | eeg                                         | -                            |
| 128       | labram-at-scale-quark-huge     | -             | -             | Supported | -         | -         | -         | -         | eeg                                         | -                            |
| 129       | labram-at-scale-quark-giant    | -             | -             | Supported | -         | -         | -         | -         | eeg                                         | -                            |
| 130       | hear-base                      | -             | -             | Supported | -         | -         | -         | -         | eeg                                         | MPS                          |
| 131       | hear-large                     | -             | -             | Supported | -         | -         | -         | -         | eeg                                         | -                            |
| 132       | brainmass                      | -             | -             | -         | -         | -         | Supported | -         | fmri                                        | MPS                          |
| 133       | braincodes                     | -             | -             | Supported | -         | -         | -         | -         | eeg                                         | MPS                          |
| 134       | brainsymphony                  | -             | -             | -         | -         | -         | Supported | -         | fmri                                        | MPS                          |
| 135       | swift                          | -             | -             | -         | -         | -         | Supported | -         | fmri                                        | MPS                          |
| 136       | neuromamba-small               | -             | -             | -         | -         | -         | Supported | -         | fmri                                        | MPS                          |
| 137       | neuromamba-base                | -             | -             | -         | -         | -         | Supported | -         | fmri                                        | MPS                          |
| 138       | neuromamba-medium              | -             | -             | -         | -         | -         | Supported | -         | fmri                                        | MPS                          |
| 139       | brainlm-650m                   | -             | -             | -         | -         | -         | Supported | -         | fmri                                        | -                            |
| 140       | denolem                        | -             | -             | Supported | -         | -         | -         | -         | eeg                                         | MPS                          |
| 141       | mind-eeg-tiny                  | -             | -             | Supported | -         | -         | -         | -         | eeg                                         | MPS                          |
| 142       | mind-eeg-small                 | -             | -             | Supported | -         | -         | -         | -         | eeg                                         | MPS                          |
| 143       | mind-eeg-base                  | -             | -             | Supported | -         | -         | -         | -         | eeg                                         | -                            |
| 144       | mind-eeg-large                 | -             | -             | Supported | -         | -         | -         | -         | eeg                                         | -                            |
| 145       | mnemodyn-orion-333             | -             | -             | -         | -         | -         | Supported | -         | fmri                                        | MPS                          |
| 146       | mnemodyn-orion-424             | -             | -             | -         | -         | -         | Supported | -         | fmri                                        | MPS                          |
| 147       | mnemodyn-orion-450             | -             | -             | -         | -         | -         | Supported | -         | fmri                                        | -                            |
| 148       | mnemodyn-orion-450-ukbiobank   | -             | -             | -         | -         | -         | Supported | -         | fmri                                        | -                            |
| 149       | eegdm                          | -             | -             | Supported | -         | -         | -         | -         | eeg                                         | MPS                          |
| 150       | lead                           | -             | -             | Supported | -         | -         | -         | -         | eeg                                         | MPS                          |
| 151       | brainharmony                   | -             | -             | -         | -         | -         | Supported | -         | fmri (400 ROIs `.npy`)                      | fmri (MPS)                   |
| 152       | lumamba-lejepa-128             | -             | -             | Supported | -         | -         | -         | -         | eeg                                         | eeg (MPS)                    |
| 153       | lumamba-lejepa-300             | -             | -             | Supported | -         | -         | -         | -         | eeg                                         | eeg (MPS)                    |
| 154       | scerebro                       | -             | -             | Supported | -         | -         | -         | -         | eeg                                         | MPS                          |
| 155       | tablet                         | -             | -             | -         | -         | -         | Supported | -         | fmri (voxel `.npy`)                         | -                            |
| **Total** | **155 models**                 | -             | -             | **105**   | **9**     | **22**    | **33**    | **8**     | -                                           | 110 inference-verified (MPS) |

Verification is **per modality**, not per model:

- The `examples/models/single/` scripts run real inference on Apple Silicon MPS
  for exactly one modality per model — `eeg` for most; `ieeg` for
  brainbert/brant/mvpformer-\*/duin/mapa/corteg-\*/diver-\*; `fmri` for
  brainlm-family models; `meg` for megxl/bbl; `fnirs` for
  jungmae/geonirs/mtrenirs.
- Other published modalities are implemented and covered by weight-free tests,
  but have not been inference-verified:
  - a verified Universal Brain EEG run does **not** imply its MEG, iEEG, fNIRS
    or fMRI paths are verified;
  - BrainOmni publishes MEG upstream, but the v0.1 adapter implements EEG only.
- CPU and CUDA are supported by the device layer but not hardware-verified — see
  each manifest's `verification` section and `obrian show <model>`.
- Weight licences vary — check `obrian show <model>`; Universal Brain weights
  are CC BY-NC 4.0 (non-commercial).

## Input formats

- `.fif .edf .bdf .vhdr .snirf .nir .hdr` via MNE, plus EEGLAB `.set`, CTF `.ds`
  directories, KIT `.sqd`/`.con`, Neuroscan/ANT `.cnt`, EGI `.mff`, Persyst
  `.lay` (the `.dat` companion rides alongside) and GDF `.gdf` through the same
  MNE layer.
- `.npy/.npz` arrays with an optional `<file>.json` sidecar (`sampling_rate`,
  `modality`, `units`, `channel_names`, `channel_units`).
- `.xdf`/`.xdf.gz` Lab Streaming Layer files via the `xdf` extra — exactly one
  physiological stream per file, marker streams become annotations, jittered LSL
  timestamps are reported never resampled.
- Blackrock `.ns1`–`.ns6`/`.nev`, Plexon `.plx` and Neuralynx `.ncs` datasets
  via the `neo` extra — one segment and one analog stream, honestly rescaled to
  volts.
- `.nwb` Neurodata Without Borders via the `nwb` extra — exactly one
  ElectricalSeries in acquisition, electrode-table labels as channel names.
- Neuroimaging via the `nifti` extra:
  - `.nii`/`.nii.gz` load as 4-D voxel recordings carrying the scanner affine
    and TR;
  - `.dtseries.nii` CIFTI dense series load transposed to `(n_grayordinates, T)`
    with the brain-structure breakdown;
  - `.ptseries.nii` CIFTI parcellated series load transposed to `(parcels, T)`
    with parcel names as channels — the format HCP distributes, feeding directly
    into the ROI-series fMRI models;
  - `.func.gii` GIFTI surface series load as `(vertices, T)` recordings.
    Geometry meshes (`.surf.gii`) and label atlases (`.label.gii`) are rejected
    with explanations — neither is a recording.
- The `parcellate` extra plus `obrian run --parcellate schaefer400` turn voxel
  volumes into ROI time series matching what fMRI models expect. Models whose
  parcellations volumetric relabelling cannot honestly produce (BrainLM: A424)
  still take pre-extracted `.npy` series.

Missing or invalid sampling rates are rejected, never guessed.

## Repository layout

| Path                     | What it is                                                                                      |
| ------------------------ | ----------------------------------------------------------------------------------------------- |
| `packages/libs/obrian`   | `obrian` package + `obrian` CLI (uv project)                                                    |
| `packages/landing`       | Next.js 16 static-export site → GitHub Pages                                                    |
| `packages/apps/cross/qt` | OBrian Desktop — native PySide6/QML app: model catalogue, recording explorer, experiment runner |
| `examples/models/`       | Executed notebooks: `all.ipynb` compares all EEG models                                         |
| `examples/benchmark/`    | Benchmark Lab notebooks: compare models on one recording (16:9 figure export)                   |
| `docs/`                  | Requirements, features, architecture, API spec                                                  |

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

Real-checkpoint validation lives in the executed `examples/models/` scripts and
notebooks — the per-model `.py` scripts also run on cpu+cuda in the manual
`workers.yaml` workflow; run them locally on your hardware for MPS verification.

## License

MIT for the original runtime code. Model weights and some vendored model
components keep their own licences — check each manifest (`obrian show <model>`)
and `packages/libs/obrian/src/obrian/vendor/NOTICE` before use. LEAF (CBCR-1.0)
and OmniEEG (CC BY-NC 4.0) are non-commercial.
