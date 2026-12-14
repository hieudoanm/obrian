# OBrian

[![PyPI](https://img.shields.io/pypi/v/obrian?logo=pypi&logoColor=white)](https://pypi.org/project/obrian/) [![Python ≥3.12](https://img.shields.io/badge/python-%E2%89%A53.12-blue?logo=python&logoColor=white)](packages/libs/obrian/pyproject.toml)

Run brain foundation models locally — the omni runtime for open brain foundation models. Discover, pull and run open brain models on your own EEG, MEG, iEEG, fMRI and fNIRS recordings.

One runtime behind a CLI (`obrian`), a Python SDK (`BrainRuntime` / `BrainClient`) and a local REST API (`obrian serve`).

## Install

Published on [PyPI](https://pypi.org/project/obrian/). `uv` is the recommended installer: it puts `obrian` in an isolated environment with its own Python, no venv or system changes needed.

**Source** (stable URL — always the latest release):

```bash
uv tool install 'obrian'
```

Requires Python ≥ 3.12 (`uv` fetches one automatically if needed).

## Optional extras

The base install is lightweight. Add the extras you need at install time:

```bash
# most models (torch + mne + numpy)
uv tool install 'obrian[models]'

# everything: all model backends + REST API + SDK client
uv tool install 'obrian[models,braindecode,universal-brain-base,brainof,brainlm,cortexmae,braingfm,brainsemantoks,fmri-lm,spera-eeg,neuralace-eeg,serve,sdk]'
```

Extras: `models` (torch/mne/numpy), `braindecode` (BIOT, CBraMod, BENDR, LaBraM, REVE, LUNA), `universal-brain-base`, `brainof`, `brainlm`, `cortexmae`, `braingfm`, `brainsemantoks`, `fmri-lm`, `spera-eeg`, `neuralace-eeg`, `serve` (REST API), `sdk` (HTTP client), `hf` (model downloads).

Using `obrian` as a library inside a project instead? Add it as a dependency:

```bash
uv add 'obrian[models,sdk]'
```

## Supported models (90)

| No. | Model | Family | Subfamily | EEG | MEG | iEEG | fMRI | fNIRS | Notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | biot-prest | braindecode | biot | Supported | - | - | - | - | BIOT/PREST variant, 16 ch, 200 Hz, 5 s |
| 2 | biot-shhs | braindecode | biot | Supported | - | - | - | - | BIOT/SHHS+PREST variant, 18 ch, 5 s |
| 3 | biot-six-datasets | braindecode | biot | Supported | - | - | - | - | 18 ch, 5 s windows |
| 4 | brainomni-base | braindecode | brainomni | Supported | - | - | - | - | needs electrode positions |
| 5 | brainomni-tiny | braindecode | brainomni | Supported | - | - | - | - | BrainOmni compact variant, 256 Hz, 2 s |
| 6 | corteg-small | braindecode | corteg | - | - | Supported | - | - | CORTEG-Small; 8 ch, 128 Hz, 1 s, positions from locs |
| 7 | corteg-stanford-pooled | braindecode | corteg | - | - | Supported | - | - | CORTEG Stanford pooled (finger flexion); same contract |
| 8 | diver-01s-tiny | braindecode | diver1 | - | - | Supported | - | - | DIVER-1 0.1s Tiny; any montage, 500 Hz, 1 s |
| 9 | diver-1s-small | braindecode | diver1 | - | - | Supported | - | - | DIVER-1 1s Small (joint iEEG/EEG upstream); any montage, 500 Hz, 2 s |
| 10 | eegdino-medium | braindecode | eegdino | Supported | - | - | - | - | 19 ch, 200 Hz, 5 s windows (medium) |
| 11 | eegdino-small | braindecode | eegdino | Supported | - | - | - | - | 19 ch, 200 Hz, 5 s windows (small) |
| 12 | geonirs-base | braindecode | geonirs | - | - | - | - | Supported | any HbO/HbR pairs, 5 Hz, 30 s, geometry from locs |
| 13 | geonirs-large | braindecode | geonirs | - | - | - | - | Supported | GeoNIRS-Large; any HbO/HbR pairs, 5 Hz, 30 s, geometry from locs |
| 14 | mvpformer-m-pretrained | braindecode | mvpformer | - | - | Supported | - | - | MVPFormer-M (2048-d, 24 layers), same contract |
| 15 | mvpformer-m-swec | braindecode | mvpformer | - | - | Supported | - | - | MVPFormer-M SWEC variant, same contract |
| 16 | mvpformer-s | braindecode | mvpformer | - | - | Supported | - | - | 32 ch, 512 Hz, 20 s windows |
| 17 | mvpformer-s-fnusa | braindecode | mvpformer | - | - | Supported | - | - | MVPFormer-S FNUSE variant, same contract |
| 18 | mvpformer-s-mayo | braindecode | mvpformer | - | - | Supported | - | - | MVPFormer-S MAYO variant, same contract |
| 19 | mvpformer-s-swec | braindecode | mvpformer | - | - | Supported | - | - | MVPFormer-S SWEC variant, 32 ch, 512 Hz, 20 s |
| 20 | samba-100s | braindecode | samba | Supported | - | - | - | - | SAMBA-100s, 94-ch montage, 128 Hz, 100 s |
| 21 | samba-2s | braindecode | samba | Supported | - | - | - | - | SAMBA-2s, 94-ch montage, 128 Hz, 2 s |
| 22 | signal-jepa | braindecode | signaljepa | Supported | - | - | - | - | 62-ch pretrain-aligned montage, 128 Hz, 2 s |
| 23 | signal-jepa-without-chans | braindecode | signaljepa | Supported | - | - | - | - | channel-agnostic, fixed 19-ch montage, 128 Hz, 2 s |
| 24 | signaljepa-contextual | braindecode | signaljepa | Supported | - | - | - | - | Signal-JEPA Contextual arch; fixed 19-ch, 128 Hz, 2 s |
| 25 | signaljepa-postlocal | braindecode | signaljepa | Supported | - | - | - | - | Signal-JEPA PostLocal arch; any channels, 128 Hz, 2 s |
| 26 | signaljepa-prelocal | braindecode | signaljepa | Supported | - | - | - | - | Signal-JEPA PreLocal variant |
| 27 | signaljepa-pretrained | braindecode | signaljepa | Supported | - | - | - | - | 19-ch montage, 128 Hz, 2 s windows |
| 28 | steegformer-base | braindecode | steegformer | Supported | - | - | - | - | 85M variant, same contract |
| 29 | steegformer-large | braindecode | steegformer | Supported | - | - | - | - | 302M variant, same contract |
| 30 | steegformer-largev2 | braindecode | steegformer | Supported | - | - | - | - | 302M, 256-slot vocab |
| 31 | steegformer-small | braindecode | steegformer | Supported | - | - | - | - | MAE transformer, 22 ch, 128 Hz, ~7.8 s |
| 32 | bbl | braindecode | - | - | Supported | - | - | - | 306-ch Elekta FIF order, 250 Hz, 0.5 s windows |
| 33 | bendr | braindecode | - | Supported | - | - | - | - | 20 ch, 4 s windows |
| 34 | brainbert | braindecode | - | - | - | Supported | - | - | 2048 Hz, any channels |
| 35 | braintokenizer | braindecode | - | Supported | - | - | - | - | BrainOmni stage-1 VQ tokenizer, 19 ch, 256 Hz, 2 s |
| 36 | brant | braindecode | - | - | - | Supported | - | - | 16 ch, 90 s windows |
| 37 | cbramod | braindecode | - | Supported | - | - | - | - | 19 ch, 30 s windows |
| 38 | codebrain | braindecode | - | Supported | - | - | - | - | 19 ch, 200 Hz, 30 s windows |
| 39 | duin | braindecode | - | - | - | Supported | - | - | sEEG speech, 10 ch, 1000 Hz, 3 s |
| 40 | eegpt | braindecode | - | Supported | - | - | - | - | 62 ch fixed montage, 256 Hz, 4 s |
| 41 | epint | braindecode | - | Supported | - | - | - | - | any channels, 256 Hz, 12 s windows |
| 42 | jungmae | braindecode | - | - | - | - | - | Supported | 40 ch (20 HbO/HbR pairs), 5 Hz, 12 s |
| 43 | labram | braindecode | - | Supported | - | - | - | - | canonical 10-10 names |
| 44 | mapa | braindecode | - | - | - | Supported | - | - | 4 ch, 2048 Hz, 1 s windows |
| 45 | megxl | braindecode | - | - | Supported | - | - | - | 306-ch Neuromag, 50 Hz, 150 s windows |
| 46 | mirepnet | braindecode | - | Supported | - | - | - | - | 45 ch motor-area montage, 250 Hz, 4 s |
| 47 | mtrenirs | braindecode | - | - | - | - | - | Supported | MtReNIRS; any HbO/HbR pairs, 10 Hz, 10 s, coords+chromophore from locs |
| 48 | neurorvq | braindecode | - | Supported | - | - | - | - | 19 ch, 200 Hz, 4 s windows (CC BY-NC) |
| 49 | pratibha2 | braindecode | - | Supported | - | - | - | - | 19-ch montage, 200 Hz, 5 s |
| 50 | sleepfm | braindecode | - | Supported | - | - | - | - | PSG encoder (EEG path), 128 Hz, 30 s, 4 ch |
| 51 | sleepfmstager | braindecode | - | Supported | - | - | - | - | SleepFM + staging head, 4 ch, 30 s |
| 52 | zuna | braindecode | - | Supported | - | - | - | - | ZUNA1.1; fixed 19-ch, 256 Hz, 1.5 s |
| 53 | brainof | brainof | - | Supported | Supported | - | Supported | - | any channel count |
| 54 | brainof-large | brainof | - | Supported | Supported | - | Supported | - | Brain-OF Large 331M; any channel count -> 512-d; MPS-verified (eeg) |
| 55 | eeg-vjepa-vit-b | eegvjepa | - | Supported | - | - | - | - | EEG-VJEPA ViT-Base; 19-ch 10-20, 5-s frames x16, 100 Hz; MPS-verified |
| 56 | eeg-vjepa-vit-m | eegvjepa | - | Supported | - | - | - | - | EEG-VJEPA ViT-Medium; 19-ch 10-20, 5-s frames x32, 100 Hz; MPS-verified |
| 57 | universal-brain-base | facebook | - | Supported | Supported | Supported | Supported | Supported | 85M, file-path input |
| 58 | universal-brain-small | facebook | - | Supported | Supported | Supported | Supported | Supported | Universal Brain Small size; same upstream pipeline |
| 59 | universal-brain-tiny | facebook | - | Supported | Supported | Supported | Supported | Supported | Universal Brain Tiny size; same upstream pipeline |
| 60 | universal-brain-xtiny | facebook | - | Supported | Supported | Supported | Supported | Supported | Universal Brain XTiny size; same upstream pipeline |
| 61 | fbert-1m | fbert | - | - | - | - | Supported | - | F-BERT-1M; 450-ROI series -> 128-d embedding; clean-room reimpl, MPS-verified |
| 62 | fbert-8m | fbert | - | - | - | - | Supported | - | F-BERT-8M; 450-ROI series -> 384-d embedding; clean-room reimpl, MPS-verified |
| 63 | luna | luna | - | Supported | - | - | - | - | topology-agnostic |
| 64 | luna-huge | luna | - | Supported | - | - | - | - | LUNA-Huge ~311M; topology-agnostic -> fixed latent; MPS-verified |
| 65 | luna-large | luna | - | Supported | - | - | - | - | LUNA-Large ~43M; topology-agnostic -> fixed latent; MPS-verified |
| 66 | neuralace-codec | neuralace-eeg | - | Supported | - | - | - | - | Neuralace SEANet+RVQ codec; 41-site EEG -> codes + 256-d latent @30 fps; MPS-verified |
| 67 | neuralace-eeg | neuralace-eeg | - | Supported | - | - | - | - | Neuralace EEG Encoder; any montage -> 41 sites @120 Hz; MPS-verified |
| 68 | neuralace-eeg-raw | neuralace-eeg | - | Supported | - | - | - | - | Neuralace encoder raw-patch variant; any montage -> 41 sites -> 768-d @30 fps; MPS-verified |
| 69 | neurolm-b | neurolm | - | Supported | - | - | - | - | NeuroLM-B neural tokenizer; 1-s channel segments @200 Hz -> 768-d tokens; MPS-verified |
| 70 | neurolm-l | neurolm | - | Supported | - | - | - | - | NeuroLM-L neural tokenizer (same 768-d tokenizer, larger LM); contract-tested |
| 71 | neurolm-xl | neurolm | - | Supported | - | - | - | - | NeuroLM-XL neural tokenizer (1.7B LM); contract-tested |
| 72 | brain-jepa | - | - | - | - | - | Supported | - | Brain-JEPA ViT-B JEPA encoder; 450-ROI (Tian-S3+Schaefer-400) `.npy`, 160 frames; MPS-verified |
| 73 | braindit | - | - | - | - | - | Supported | - | BrainDiT Stage-3 encoder; 424-ROI AA424 `.npy`, 40-TR clips; MPS-verified |
| 74 | braingfm | - | - | - | - | - | Supported | - | BrainGFM (ICLR 2026); Schaefer-100 FC `(100, 100)` `.npy` input; MPS-verified |
| 75 | brainlm | - | - | - | - | - | Supported | - | A424-parcel `.npy` input |
| 76 | brainpro | - | - | Supported | - | - | - | - | BrainPro V1; EEG channel-set weights; MPS-verified |
| 77 | brainsemantoks | - | - | - | - | - | Supported | - | Brain-Semantoks; 457-ROI `(457, T)` `.npy`, 100-TR crops; MPS-verified |
| 78 | cortexmae | - | - | - | - | - | Supported | - | CortexMAE parcel variant; Schaefer-400 `(400, T)` `.npy` input; MPS-verified |
| 79 | eeg-x | - | - | Supported | - | - | - | - | EEG-X (Emotiv TUAB); EEG; MPS-verified |
| 80 | fmri-lm | - | - | - | - | - | Supported | - | fMRI-LM stage-1 VQ tokenizer; 450-ROI `(450, T)` `.npy`, 160-TR windows; MPS-verified |
| 81 | meggpt | - | - | - | Supported | - | - | - | MEG-GPT; Glasser-52 source-space parcels @250 Hz; MPS-verified |
| 82 | mendr | - | - | Supported | - | Supported | - | - | MENDR; any ch <=128 @200 Hz -> 192-d per 6-s epoch; MPS-verified (eeg) |
| 83 | neuro-gpt | - | - | Supported | - | - | - | - | Neuro-GPT Conformer encoder; 22-ch fixed montage, 2-s chunks @250 Hz; MPS-verified |
| 84 | neurostorm | - | - | - | - | - | Supported | - | NeuroSTORM MAE encoder; 96x96x96x20-frame volumes `.npy`; MPS-verified |
| 85 | omnifmri | - | - | - | - | - | Supported | - | Omni-fMRI ViT-MAE encoder; 96x96x96x40-frame volumes `.npy`; MPS-verified |
| 86 | panluna | - | - | Supported | - | - | - | - | PanLUNA 5.4M; electrode positions from channel names @256 Hz -> 256-d latents; MPS-verified |
| 87 | popt | - | - | - | - | Supported | - | - | PopT population model over BrainBERT electrode features; MPS-verified |
| 88 | reve | - | - | Supported | - | - | - | - | electrode positions, arbitrary montages |
| 89 | spera-eeg | - | - | Supported | - | - | - | - | SPERA-Base; any montage via channel-name coords, 200 Hz, 1-s patches; MPS-verified |
| 90 | spotr | - | - | Supported | - | Supported | - | - | SPOTR-Base 62.5M; <=128 ch @200 Hz -> 512-d CLS; MPS-verified (eeg) |
| **Total** | **90 models** | - | - | **57** | **9** | **21** | **17** | **8** | — |

Verification is per modality. `examples/models/single/` scripts run real inference on Apple Silicon MPS for one modality per model (`eeg` for most, `ieeg` for brainbert/brant/mvpformer-_/duin/mapa, `fmri` for brainlm, `meg` for megxl/bbl, `fnirs` for jungmae/geonirs-base/geonirs-large/mtrenirs, `ieeg` for corteg-_/diver-_, `eeg` for signaljepa-contextual/postlocal/zuna/universal-brain-_). All 88 verified adapters have executed real-inference scripts on Apple Silicon MPS. Other modalities are implemented and covered by weight-free tests but are not inference-verified: Universal Brain EEG does not imply MEG/iEEG/fNIRS/fMRI; Brain-OF EEG does not imply MEG/fMRI. BrainOmni publishes MEG upstream but the v0.1 adapter implements EEG only. CPU and CUDA are supported but not hardware-verified. Run `obrian inspect <model> --json` for the per-modality `verification` block.

## Quickstart

```bash
# 1. see what's available
obrian search

# 2. pull a model (downloads weights to ~/.obrian/models/)
obrian pull biot-six-datasets

# 3. run it on a recording
obrian run biot-six-datasets -i recording.fif --modality eeg

# 4. inspect a model without loading weights
obrian inspect biot-six-datasets

# 5. check what's installed / loaded
obrian list
obrian ps
```

Input formats: MNE-readable files (`.fif`, `.edf`, `.bdf`, `.vhdr`, `.snirf`) plus `.npy`/`.npz` for models that accept raw arrays. Every run returns embeddings plus provenance (device, preprocessing, checkpoint hash).

## REST API

```bash
obrian serve            # binds 127.0.0.1:11435
```

Endpoints: `GET /api/models`, `GET /api/models/{id}`, `POST /api/models/{id}/load`, `POST /api/models/{id}/unload`, `POST /api/encode`, plus `/api/health` and `/api/version`.

## Python SDK

```python
from obrian import BrainRuntime

runtime = BrainRuntime()
handle = runtime.load("biot-six-datasets", device="auto")
result = handle.encode(recording)   # -> embeddings + provenance
```

Remote server: `from obrian.sdk import BrainClient` (`[sdk]` extra).

## Verify the install

```bash
obrian version    # -> 0.0.1
obrian list       # installed models
obrian pull biot-six-datasets && obrian run biot-six-datasets -i <your-eeg-file>
```

## Notes

- Weights are **not** bundled — `obrian pull` downloads them per model.
- Some weights carry their own licences (e.g. REVE Responsible Use, BrainLM CC BY-NC-ND); check `obrian show <model>` before redistribution.
- Docs: <https://hieudoanm.github.io/obrian/docs/>
