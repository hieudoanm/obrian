# OBrian

[![PyPI](https://img.shields.io/pypi/v/obrian?logo=pypi&logoColor=white)](https://pypi.org/project/obrian/)
[![Python ≥3.12](https://img.shields.io/badge/python-%E2%89%A53.12-blue?logo=python&logoColor=white)](packages/libs/obrian/pyproject.toml)

Run brain foundation models locally — the omni runtime for open brain foundation
models. Discover, pull and run open brain models on your own EEG, MEG, iEEG,
fMRI and fNIRS recordings.

One runtime behind a CLI (`obrian`), a Python SDK (`BrainRuntime` /
`BrainClient`) and a local REST API (`obrian serve`).

## Install

Published on [PyPI](https://pypi.org/project/obrian/). `uv` is the recommended
installer: it puts `obrian` in an isolated environment with its own Python, no
venv or system changes needed.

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
uv tool install 'obrian[models,braindecode,universal-brain,brainof,brainlm,cortexmae,braingfm,brainsemantoks,fmri-lm,spera-eeg,neuralace-eeg,serve,sdk]'
```

Extras:

- Core: `models` (torch/mne/numpy), `serve` (REST API), `sdk` (HTTP client),
  `hf` (model downloads), `benchmark` (Benchmark Lab + probes).
- Data: `nifti` (NIfTI/CIFTI ingestion), `parcellate` (atlas parcellation).
- Families: `braindecode` (BIOT, CBraMod, BENDR, LaBraM, REVE, LUNA),
  `universal-brain`, `brainof`, `brainlm`, `cortexmae`, `braingfm`,
  `brainsemantoks`, `fmri-lm`, `spera-eeg`, `neuralace-eeg`, `manas1`, `legend`,
  `eegmamba`, `singlem`, `mantis`, `labram-at-scale`, `physiowave-t`,
  `tfm-tokenizer`, `leaf`, `lingsante-pulse`, `omni-eeg`, `hear`, `brainmass`,
  `braincodes`, `brainsymphony`, `swift`, `neuromamba`, `denolem`, `mind-eeg`,
  `mnemodyn`, `lead`, `eegdm`, `brainharmony`, `lumamba`, `scerebro`, `tablet`.

Using `obrian` as a library inside a project instead? Add it as a dependency:

```bash
uv add 'obrian[models,sdk]'
```

## Supported models (155)

| No.       | Model                          | Family        | Subfamily     | EEG       | MEG       | iEEG      | fMRI      | fNIRS     | Notes                                                                                          |
| --------- | ------------------------------ | ------------- | ------------- | --------- | --------- | --------- | --------- | --------- | ---------------------------------------------------------------------------------------------- |
| 1         | axon                           | braindecode   | -             | Supported | -         | -         | -         | -         | AXON; fixed 19-ch 10-20, 200 Hz, 10 s; internal z-score                                        |
| 2         | barista-coords                 | braindecode   | barista       | -         | -         | Supported | -         | -         | BaRISTA coords; any iEEG montage via MNE electrode positions, 2048 Hz, 3 s                     |
| 3         | biot-prest                     | braindecode   | biot          | Supported | -         | -         | -         | -         | BIOT/PREST variant, 16 ch, 200 Hz, 5 s                                                         |
| 4         | biot-shhs                      | braindecode   | biot          | Supported | -         | -         | -         | -         | BIOT/SHHS+PREST variant, 18 ch, 5 s                                                            |
| 5         | biot-six-datasets              | braindecode   | biot          | Supported | -         | -         | -         | -         | 18 ch, 5 s windows                                                                             |
| 6         | brainomni-base                 | braindecode   | brainomni     | Supported | -         | -         | -         | -         | needs electrode positions                                                                      |
| 7         | brainomni-tiny                 | braindecode   | brainomni     | Supported | -         | -         | -         | -         | BrainOmni compact variant, 256 Hz, 2 s                                                         |
| 8         | corteg-small                   | braindecode   | corteg        | -         | -         | Supported | -         | -         | CORTEG-Small; 8 ch, 128 Hz, 1 s, positions from locs                                           |
| 9         | corteg-stanford-pooled         | braindecode   | corteg        | -         | -         | Supported | -         | -         | CORTEG Stanford pooled (finger flexion); same contract                                         |
| 10        | diver-01s-tiny                 | braindecode   | diver1        | -         | -         | Supported | -         | -         | DIVER-1 0.1s Tiny; any montage, 500 Hz, 1 s                                                    |
| 11        | diver-1s-small                 | braindecode   | diver1        | -         | -         | Supported | -         | -         | DIVER-1 1s Small (joint iEEG/EEG upstream); any montage, 500 Hz, 2 s                           |
| 12        | eegdino-medium                 | braindecode   | eegdino       | Supported | -         | -         | -         | -         | 19 ch, 200 Hz, 5 s windows (medium)                                                            |
| 13        | eegdino-small                  | braindecode   | eegdino       | Supported | -         | -         | -         | -         | 19 ch, 200 Hz, 5 s windows (small)                                                             |
| 14        | geonirs-base                   | braindecode   | geonirs       | -         | -         | -         | -         | Supported | any HbO/HbR pairs, 5 Hz, 30 s, geometry from locs                                              |
| 15        | geonirs-large                  | braindecode   | geonirs       | -         | -         | -         | -         | Supported | GeoNIRS-Large; any HbO/HbR pairs, 5 Hz, 30 s, geometry from locs                               |
| 16        | mvpformer-m-pretrained         | braindecode   | mvpformer     | -         | -         | Supported | -         | -         | MVPFormer-M (2048-d, 24 layers), same contract                                                 |
| 17        | mvpformer-m-swec               | braindecode   | mvpformer     | -         | -         | Supported | -         | -         | MVPFormer-M SWEC variant, same contract                                                        |
| 18        | mvpformer-s                    | braindecode   | mvpformer     | -         | -         | Supported | -         | -         | 32 ch, 512 Hz, 20 s windows                                                                    |
| 19        | mvpformer-s-fnusa              | braindecode   | mvpformer     | -         | -         | Supported | -         | -         | MVPFormer-S FNUSE variant, same contract                                                       |
| 20        | mvpformer-s-mayo               | braindecode   | mvpformer     | -         | -         | Supported | -         | -         | MVPFormer-S MAYO variant, same contract                                                        |
| 21        | mvpformer-s-swec               | braindecode   | mvpformer     | -         | -         | Supported | -         | -         | MVPFormer-S SWEC variant, 32 ch, 512 Hz, 20 s                                                  |
| 22        | samba-100s                     | braindecode   | samba         | Supported | -         | -         | -         | -         | SAMBA-100s, 94-ch montage, 128 Hz, 100 s                                                       |
| 23        | samba-2s                       | braindecode   | samba         | Supported | -         | -         | -         | -         | SAMBA-2s, 94-ch montage, 128 Hz, 2 s                                                           |
| 24        | signal-jepa                    | braindecode   | signaljepa    | Supported | -         | -         | -         | -         | 62-ch pretrain-aligned montage, 128 Hz, 2 s                                                    |
| 25        | signal-jepa-without-chans      | braindecode   | signaljepa    | Supported | -         | -         | -         | -         | channel-agnostic, fixed 19-ch montage, 128 Hz, 2 s                                             |
| 26        | signaljepa-contextual          | braindecode   | signaljepa    | Supported | -         | -         | -         | -         | Signal-JEPA Contextual arch; fixed 19-ch, 128 Hz, 2 s                                          |
| 27        | signaljepa-postlocal           | braindecode   | signaljepa    | Supported | -         | -         | -         | -         | Signal-JEPA PostLocal arch; any channels, 128 Hz, 2 s                                          |
| 28        | signaljepa-prelocal            | braindecode   | signaljepa    | Supported | -         | -         | -         | -         | Signal-JEPA PreLocal variant                                                                   |
| 29        | signaljepa-pretrained          | braindecode   | signaljepa    | Supported | -         | -         | -         | -         | 19-ch montage, 128 Hz, 2 s windows                                                             |
| 30        | steegformer-base               | braindecode   | steegformer   | Supported | -         | -         | -         | -         | 85M variant, same contract                                                                     |
| 31        | steegformer-large              | braindecode   | steegformer   | Supported | -         | -         | -         | -         | 302M variant, same contract                                                                    |
| 32        | steegformer-largev2            | braindecode   | steegformer   | Supported | -         | -         | -         | -         | 302M, 256-slot vocab                                                                           |
| 33        | steegformer-small              | braindecode   | steegformer   | Supported | -         | -         | -         | -         | MAE transformer, 22 ch, 128 Hz, ~7.8 s                                                         |
| 34        | bbl                            | braindecode   | -             | -         | Supported | -         | -         | -         | 306-ch Elekta FIF order, 250 Hz, 0.5 s windows                                                 |
| 35        | bendr                          | braindecode   | -             | Supported | -         | -         | -         | -         | 20 ch, 4 s windows                                                                             |
| 36        | brainbert                      | braindecode   | -             | -         | -         | Supported | -         | -         | 2048 Hz, any channels                                                                          |
| 37        | braintokenizer                 | braindecode   | -             | Supported | -         | -         | -         | -         | BrainOmni stage-1 VQ tokenizer, 19 ch, 256 Hz, 2 s                                             |
| 38        | brant                          | braindecode   | -             | -         | -         | Supported | -         | -         | 16 ch, 90 s windows                                                                            |
| 39        | cbramod                        | braindecode   | -             | Supported | -         | -         | -         | -         | 19 ch, 30 s windows                                                                            |
| 40        | codebrain                      | braindecode   | -             | Supported | -         | -         | -         | -         | 19 ch, 200 Hz, 30 s windows                                                                    |
| 41        | duin                           | braindecode   | -             | -         | -         | Supported | -         | -         | sEEG speech, 10 ch, 1000 Hz, 3 s                                                               |
| 42        | eegpt                          | braindecode   | -             | Supported | -         | -         | -         | -         | 62 ch fixed montage, 256 Hz, 4 s                                                               |
| 43        | epint                          | braindecode   | -             | Supported | -         | -         | -         | -         | any channels, 256 Hz, 12 s windows                                                             |
| 44        | jungmae                        | braindecode   | -             | -         | -         | -         | -         | Supported | 40 ch (20 HbO/HbR pairs), 5 Hz, 12 s                                                           |
| 45        | labram                         | braindecode   | -             | Supported | -         | -         | -         | -         | canonical 10-10 names                                                                          |
| 46        | labram-braindecode             | braindecode   | labram        | Supported | -         | -         | -         | -         | LaBraM braindecode-converted weights; canonical 10-10 names                                    |
| 47        | mapa                           | braindecode   | -             | -         | -         | Supported | -         | -         | 4 ch, 2048 Hz, 1 s windows                                                                     |
| 48        | megxl                          | braindecode   | -             | -         | Supported | -         | -         | -         | 306-ch Neuromag, 50 Hz, 150 s windows                                                          |
| 49        | mirepnet                       | braindecode   | -             | Supported | -         | -         | -         | -         | 45 ch motor-area montage, 250 Hz, 4 s                                                          |
| 50        | mtrenirs                       | braindecode   | -             | -         | -         | -         | -         | Supported | MtReNIRS; any HbO/HbR pairs, 10 Hz, 10 s, coords+chromophore from locs                         |
| 51        | neurorvq                       | braindecode   | -             | Supported | -         | -         | -         | -         | 19 ch, 200 Hz, 4 s windows (CC BY-NC)                                                          |
| 52        | pratibha2                      | braindecode   | -             | Supported | -         | -         | -         | -         | 19-ch montage, 200 Hz, 5 s                                                                     |
| 53        | sleepfm                        | braindecode   | -             | Supported | -         | -         | -         | -         | PSG encoder (EEG path), 128 Hz, 30 s, 4 ch                                                     |
| 54        | sleepfmstager                  | braindecode   | -             | Supported | -         | -         | -         | -         | SleepFM + staging head, 4 ch, 30 s                                                             |
| 55        | tfm-tokenizer                  | braindecode   | tfm_tokenizer | Supported | -         | -         | -         | -         | TFM-Tokenizer VQ-VAE; any ch, 200 Hz, 10 s                                                     |
| 56        | zuna                           | braindecode   | -             | Supported | -         | -         | -         | -         | ZUNA1.1; fixed 19-ch, 256 Hz, 1.5 s                                                            |
| 57        | brainof                        | brainof       | -             | Supported | Supported | -         | Supported | -         | any channel count                                                                              |
| 58        | brainof-large                  | brainof       | -             | Supported | Supported | -         | Supported | -         | Brain-OF Large 331M; any channel count -> 512-d; MPS-verified (eeg)                            |
| 59        | eeg-vjepa-vit-b                | eegvjepa      | -             | Supported | -         | -         | -         | -         | EEG-VJEPA ViT-Base; 19-ch 10-20, 5-s frames x16, 100 Hz; MPS-verified                          |
| 60        | eeg-vjepa-vit-m                | eegvjepa      | -             | Supported | -         | -         | -         | -         | EEG-VJEPA ViT-Medium; 19-ch 10-20, 5-s frames x32, 100 Hz; MPS-verified                        |
| 61        | universal-brain-base           | facebook      | -             | Supported | Supported | Supported | Supported | Supported | 85M, file-path input                                                                           |
| 62        | universal-brain-small          | facebook      | -             | Supported | Supported | Supported | Supported | Supported | Universal Brain Small size; same upstream pipeline                                             |
| 63        | universal-brain-tiny           | facebook      | -             | Supported | Supported | Supported | Supported | Supported | Universal Brain Tiny size; same upstream pipeline                                              |
| 64        | universal-brain-xtiny          | facebook      | -             | Supported | Supported | Supported | Supported | Supported | Universal Brain XTiny size; same upstream pipeline                                             |
| 65        | fbert-1m                       | fbert         | -             | -         | -         | -         | Supported | -         | F-BERT-1M; 450-ROI series -> 128-d embedding; clean-room reimpl, MPS-verified                  |
| 66        | fbert-8m                       | fbert         | -             | -         | -         | -         | Supported | -         | F-BERT-8M; 450-ROI series -> 384-d embedding; clean-room reimpl, MPS-verified                  |
| 67        | luna                           | luna          | -             | Supported | -         | -         | -         | -         | topology-agnostic                                                                              |
| 68        | luna-huge                      | luna          | -             | Supported | -         | -         | -         | -         | LUNA-Huge ~311M; topology-agnostic -> fixed latent; MPS-verified                               |
| 69        | luna-large                     | luna          | -             | Supported | -         | -         | -         | -         | LUNA-Large ~43M; topology-agnostic -> fixed latent; MPS-verified                               |
| 70        | pratibha-1-medium              | manas1        | -             | Supported | -         | -         | -         | -         | MANAS-1 medium; 32-layer, any ch, 200 Hz                                                       |
| 71        | pratibha-1-small               | manas1        | -             | Supported | -         | -         | -         | -         | MANAS-1 small; 12-layer, any ch, 200 Hz                                                        |
| 72        | neuralace-codec                | neuralace-eeg | -             | Supported | -         | -         | -         | -         | Neuralace SEANet+RVQ codec; 41-site EEG -> codes + 256-d latent @30 fps; MPS-verified          |
| 73        | neuralace-eeg                  | neuralace-eeg | -             | Supported | -         | -         | -         | -         | Neuralace EEG Encoder; any montage -> 41 sites @120 Hz; MPS-verified                           |
| 74        | neuralace-eeg-raw              | neuralace-eeg | -             | Supported | -         | -         | -         | -         | Neuralace encoder raw-patch variant; any montage -> 41 sites -> 768-d @30 fps; MPS-verified    |
| 75        | neurolm-b                      | neurolm       | -             | Supported | -         | -         | -         | -         | NeuroLM-B neural tokenizer; 1-s channel segments @200 Hz -> 768-d tokens; MPS-verified         |
| 76        | neurolm-l                      | neurolm       | -             | Supported | -         | -         | -         | -         | NeuroLM-L neural tokenizer (same 768-d tokenizer, larger LM); contract-tested                  |
| 77        | neurolm-xl                     | neurolm       | -             | Supported | -         | -         | -         | -         | NeuroLM-XL neural tokenizer (1.7B LM); contract-tested                                         |
| 78        | physiowave-t                   | physiowave    | -             | Supported | -         | -         | -         | -         | PhysioWave-T C1; 19-slot 10-20, 256 Hz, 4 s                                                    |
| 79        | brain-jepa                     | -             | -             | -         | -         | -         | Supported | -         | Brain-JEPA ViT-B JEPA encoder; 450-ROI (Tian-S3+Schaefer-400) `.npy`, 160 frames; MPS-verified |
| 80        | braindit                       | -             | -             | -         | -         | -         | Supported | -         | BrainDiT Stage-3 encoder; 424-ROI AA424 `.npy`, 40-TR clips; MPS-verified                      |
| 81        | braingfm                       | -             | -             | -         | -         | -         | Supported | -         | BrainGFM (ICLR 2026); Schaefer-100 FC `(100, 100)` `.npy` input; MPS-verified                  |
| 82        | brainlm                        | -             | -             | -         | -         | -         | Supported | -         | A424-parcel `.npy` input                                                                       |
| 83        | brainpro                       | -             | -             | Supported | -         | -         | -         | -         | BrainPro V1; EEG channel-set weights; MPS-verified                                             |
| 84        | brainsemantoks                 | -             | -             | -         | -         | -         | Supported | -         | Brain-Semantoks; 457-ROI `(457, T)` `.npy`, 100-TR crops; MPS-verified                         |
| 85        | cortexmae                      | -             | -             | -         | -         | -         | Supported | -         | CortexMAE parcel variant; Schaefer-400 `(400, T)` `.npy` input; MPS-verified                   |
| 86        | cortexmae-a424                 | -             | -             | -         | -         | -         | Supported | -         | CortexMAE A424 variant; `(424, T)` `.npy` input                                                |
| 87        | cortexmae-schaefer1000         | -             | -             | -         | -         | -         | Supported | -         | CortexMAE Schaefer-1000 variant; `(1000, T)` `.npy` input                                      |
| 88        | cortexmae-schaefer400-seed2    | -             | -             | -         | -         | -         | Supported | -         | CortexMAE Schaefer-400 seed-5402; `(400, T)` `.npy` input                                      |
| 89        | eeg-x                          | -             | -             | Supported | -         | -         | -         | -         | EEG-X (Emotiv TUAB); EEG; MPS-verified                                                         |
| 90        | eeg-x-dreamer                  | -             | -             | Supported | -         | -         | -         | -         | EEG-X DREAMER task variant; 14-site EPOC montage                                               |
| 91        | eeg-x-stew                     | -             | -             | Supported | -         | -         | -         | -         | EEG-X STEW affective-state variant; 14-site EPOC montage                                       |
| 92        | eeg-x-tuev                     | -             | -             | Supported | -         | -         | -         | -         | EEG-X TUEV (TUH EEG events) variant; 19-site TUH montage                                       |
| 93        | eegmamba                       | -             | -             | Supported | -         | -         | -         | -         | EEGMamba; 19-ch TUH, 200 Hz, 30 s, Mamba2                                                      |
| 94        | fmri-lm                        | -             | -             | -         | -         | -         | Supported | -         | fMRI-LM stage-1 VQ tokenizer; 450-ROI `(450, T)` `.npy`, 160-TR windows; MPS-verified          |
| 95        | labram-at-scale-atom-base      | -             | -             | Supported | -         | -         | -         | -         | LaBraM-at-Scale Atom-B; 200 Hz, 1 s patches                                                    |
| 96        | legend                         | -             | -             | Supported | -         | -         | -         | -         | LEGEND; STFT + Mamba2, 200 Hz                                                                  |
| 97        | mantis-8m                      | -             | -             | Supported | -         | -         | -         | -         | Mantis-8M; univariate, 250 Hz, 512-sample                                                      |
| 98        | meggpt                         | -             | -             | -         | Supported | -         | -         | -         | MEG-GPT; Glasser-52 source-space parcels @250 Hz; MPS-verified                                 |
| 99        | mendr                          | -             | -             | Supported | -         | Supported | -         | -         | MENDR; any ch <=128 @200 Hz -> 192-d per 6-s epoch; MPS-verified (eeg)                         |
| 100       | neuro-gpt                      | -             | -             | Supported | -         | -         | -         | -         | Neuro-GPT Conformer encoder; 22-ch fixed montage, 2-s chunks @250 Hz; MPS-verified             |
| 101       | neurostorm                     | -             | -             | -         | -         | -         | Supported | -         | NeuroSTORM MAE encoder; 96x96x96x20-frame volumes `.npy`; MPS-verified                         |
| 102       | omnifmri                       | -             | -             | -         | -         | -         | Supported | -         | Omni-fMRI ViT-MAE encoder; 96x96x96x40-frame volumes `.npy`; MPS-verified                      |
| 103       | panluna                        | -             | -             | Supported | -         | -         | -         | -         | PanLUNA 5.4M; electrode positions from channel names @256 Hz -> 256-d latents; MPS-verified    |
| 104       | popt                           | -             | -             | -         | -         | Supported | -         | -         | PopT population model over BrainBERT electrode features; MPS-verified                          |
| 105       | reve                           | -             | -             | Supported | -         | -         | -         | -         | electrode positions, arbitrary montages                                                        |
| 106       | reve-large                     | -             | -             | Supported | -         | -         | -         | -         | REVE Large; electrode positions, arbitrary montages                                            |
| 107       | reve-small                     | -             | -             | Supported | -         | -         | -         | -         | REVE Small; electrode positions, arbitrary montages                                            |
| 108       | singlem                        | -             | -             | Supported | -         | -         | -         | -         | SingLEM; per-channel, 128 Hz, <=16 s                                                           |
| 109       | spera-eeg                      | -             | -             | Supported | -         | -         | -         | -         | SPERA-Base; any montage via channel-name coords, 200 Hz, 1-s patches; MPS-verified             |
| 110       | spotr                          | -             | -             | Supported | -         | Supported | -         | -         | SPOTR-Base 62.5M; <=128 ch @200 Hz -> 512-d CLS; MPS-verified (eeg)                            |
| 111       | leaf                           | -             | -             | Supported | -         | -         | -         | -         | LEAF dual-branch tower; fixed 65-ch template, 200 Hz, 10 s; non-commercial CBCR weights        |
| 112       | lingsante-pulse                | -             | -             | Supported | -         | -         | -         | -         | LingSante-Pulse; any montage, 128 Hz, 30 s windows                                             |
| 113       | omni-eeg                       | -             | -             | Supported | -         | -         | -         | -         | OmniEEG-0.1 282M; any montage via Brain_Atlas, 200 Hz, 4 s; CC BY-NC weights                   |
| 114       | eeg-fm-masking-mae-r9cm-l2     | braindecode   | guetschel2026 | Supported | -         | -         | -         | -         | Guetschel2026 MAE r9cm L2; fixed 19-ch montage, 200 Hz, 5 s                                    |
| 115       | eeg-fm-masking-jepa-r9cm-l2    | braindecode   | guetschel2026 | Supported | -         | -         | -         | -         | Guetschel2026 JEPA r9cm L2; fixed 19-ch montage, 200 Hz, 5 s                                   |
| 116       | eeg-fm-masking-mae-r6cm-l2     | braindecode   | guetschel2026 | Supported | -         | -         | -         | -         | Guetschel2026 MAE r6cm L2; fixed 19-ch montage, 200 Hz, 5 s                                    |
| 117       | eeg-fm-masking-jepa-r6cm-l2    | braindecode   | guetschel2026 | Supported | -         | -         | -         | -         | Guetschel2026 JEPA r6cm L2; fixed 19-ch montage, 200 Hz, 5 s                                   |
| 118       | eeg-fm-masking-mae-r12cm-l2    | braindecode   | guetschel2026 | Supported | -         | -         | -         | -         | Guetschel2026 MAE r12cm L2; fixed 19-ch montage, 200 Hz, 5 s                                   |
| 119       | eeg-fm-masking-jepa-r12cm-l2   | braindecode   | guetschel2026 | Supported | -         | -         | -         | -         | Guetschel2026 JEPA r12cm L2; fixed 19-ch montage, 200 Hz, 5 s                                  |
| 120       | eeg-fm-masking-mae-r9cm-l4     | braindecode   | guetschel2026 | Supported | -         | -         | -         | -         | Guetschel2026 MAE r9cm L4; fixed 19-ch montage, 200 Hz, 5 s                                    |
| 121       | labram-at-scale-atom-large     | -             | -             | Supported | -         | -         | -         | -         | LaBraM-at-Scale Atom-L (400-d, 24 layers); scale_0.01 norm                                     |
| 122       | labram-at-scale-atom-huge      | -             | -             | Supported | -         | -         | -         | -         | LaBraM-at-Scale Atom-H (800-d, 48 layers); scale_0.01 norm                                     |
| 123       | labram-at-scale-molecule-base  | -             | -             | Supported | -         | -         | -         | -         | LaBraM-at-Scale Molecule-B (200-d, 12 layers); z-score clip-15 norm                            |
| 124       | labram-at-scale-molecule-large | -             | -             | Supported | -         | -         | -         | -         | LaBraM-at-Scale Molecule-L (400-d, 24 layers); z-score clip-15 norm                            |
| 125       | labram-at-scale-molecule-huge  | -             | -             | Supported | -         | -         | -         | -         | LaBraM-at-Scale Molecule-H (800-d, 48 layers); z-score clip-15 norm                            |
| 126       | labram-at-scale-quark-base     | -             | -             | Supported | -         | -         | -         | -         | LaBraM-at-Scale Quark-B (200-d, 12 layers); scale_0.01 norm                                    |
| 127       | labram-at-scale-quark-large    | -             | -             | Supported | -         | -         | -         | -         | LaBraM-at-Scale Quark-L (400-d, 24 layers); scale_0.01 norm                                    |
| 128       | labram-at-scale-quark-huge     | -             | -             | Supported | -         | -         | -         | -         | LaBraM-at-Scale Quark-H (800-d, 48 layers); scale_0.01 norm                                    |
| 129       | labram-at-scale-quark-giant    | -             | -             | Supported | -         | -         | -         | -         | LaBraM-at-Scale Quark-G (1600-d, 64 layers, ~2B params, 8 GB); scale_0.01 norm                 |
| 130       | hear-base                      | -             | -             | Supported | -         | -         | -         | -         | HEAR Base; montage-agnostic via 3D coords, 200 Hz, 4 s windows                                 |
| 131       | hear-large                     | -             | -             | Supported | -         | -         | -         | -         | HEAR Large; montage-agnostic via 3D coords, 200 Hz, 4 s windows                                |
| 132       | brainmass                      | -             | -             | -         | -         | -         | Supported | -         | BrainMass; Schaefer-100 series -> whole-scan Pearson FC -> 800-d                               |
| 133       | braincodes                     | -             | -             | Supported | -         | -         | -         | -         | BrainCodes; montage-agnostic, 250 Hz, 10 s windows, median/MAD norm                            |
| 134       | brainsymphony                  | -             | -             | -         | -         | -         | Supported | -         | BrainSymphony functional branch; 450-ROI x 200-TP windows                                      |
| 135       | swift                          | -             | -             | -         | -         | -         | Supported | -         | SwiFT; 96^3x20-frame voxel clips, contrastive encoder                                          |
| 136       | neuromamba-small               | -             | -             | -         | -         | -         | Supported | -         | NeuroMamba-S (E128); 96^3x20-frame voxel clips, Mamba2                                         |
| 137       | neuromamba-base                | -             | -             | -         | -         | -         | Supported | -         | NeuroMamba-B (E192, paper main); 96^3x20-frame voxel clips                                     |
| 138       | neuromamba-medium              | -             | -             | -         | -         | -         | Supported | -         | NeuroMamba-M (E256); 96^3x20-frame voxel clips                                                 |
| 139       | brainlm-650m                   | -             | -             | -         | -         | -         | Supported | -         | BrainLM 650M (hidden 1280, 32 layers); A424 fMRI                                               |
| 140       | denolem                        | -             | -             | Supported | -         | -         | -         | -         | DenoLEM (101.3M); montage-agnostic EEG, non-commercial                                         |
| 141       | mind-eeg-tiny                  | -             | -             | Supported | -         | -         | -         | -         | MIND-EEG Tiny (17.8M, 384-d); montage-agnostic EEG                                             |
| 142       | mind-eeg-small                 | -             | -             | Supported | -         | -         | -         | -         | MIND-EEG Small (39.0M, 384-d)                                                                  |
| 143       | mind-eeg-base                  | -             | -             | Supported | -         | -         | -         | -         | MIND-EEG Base (69.3M, 512-d)                                                                   |
| 144       | mind-eeg-large                 | -             | -             | Supported | -         | -         | -         | -         | MIND-EEG Large (108.2M, 640-d)                                                                 |
| 145       | mnemodyn-orion-333             | -             | -             | -         | -         | -         | Supported | -         | MnemoDyn Orion-333 (197M); Gordon333+subcortical fMRI                                          |
| 146       | mnemodyn-orion-424             | -             | -             | -         | -         | -         | Supported | -         | MnemoDyn Orion-424 (154M); 424-ROI fMRI                                                        |
| 147       | mnemodyn-orion-450             | -             | -             | -         | -         | -         | Supported | -         | MnemoDyn Orion-450 (154M); Schaefer-400+Tian-50 fMRI                                           |
| 148       | mnemodyn-orion-450-ukbiobank   | -             | -             | -         | -         | -         | Supported | -         | MnemoDyn Orion-450 UKB (148M); UK Biobank pretraining                                          |
| 149       | eegdm                          | -             | -             | Supported | -         | -         | -         | -         | EEGDM (5.9M); channel-conditional diffusion backbone, bipolar TCP                              |
| 150       | lead                           | -             | -             | Supported | -         | -         | -         | -         | LEAD (3.3M); Alzheimer's-detection EEG foundation model                                        |
| 151       | brainharmony                   | -             | -             | -         | -         | -         | Supported | -         | fmri (400 ROIs `.npy`)                                                                         | fmri (MPS) |
| 152       | lumamba-lejepa-128             | -             | -             | Supported | -         | -         | -         | -         | eeg                                                                                            | eeg (MPS)  |
| 153       | lumamba-lejepa-300             | -             | -             | Supported | -         | -         | -         | -         | eeg                                                                                            | eeg (MPS)  |
| 154       | scerebro                       | -             | -             | Supported | -         | -         | -         | -         | eeg                                                                                            | -          |
| 155       | tablet                         | -             | -             | -         | -         | -         | Supported | -         | fmri ((T,<=96^3) `.npy`)                                                                       | -          |
| **Total** | **155 models**                 | -             | -             | **105**   | **9**     | **22**    | **33**    | **8**     | —                                                                                              |

Verification is per modality:

- `examples/models/single/` scripts run real inference on Apple Silicon MPS for
  one modality per model — `eeg` for most; `ieeg` for
  brainbert/brant/mvpformer-\*/duin/mapa/corteg-\*/diver-\*; `fmri` for
  brainlm-family models; `meg` for megxl/bbl; `fnirs` for
  jungmae/geonirs/mtrenirs.
- All **110** verified adapters have executed real-inference scripts on Apple
  Silicon MPS.
- Other declared modalities are implemented and covered by weight-free tests but
  are not inference-verified:
  - Universal Brain EEG does not imply MEG/iEEG/fNIRS/fMRI.
  - Brain-OF EEG does not imply MEG/fMRI.
  - BrainOmni publishes MEG upstream, but the v0.1 adapter implements EEG only.
- CPU and CUDA are supported but not hardware-verified.
- Run `obrian inspect <model> --json` for the per-modality `verification` block.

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

Input formats:

- MNE-readable files — `.fif`, `.edf`, `.bdf`, `.vhdr`, `.snirf`, `.nir`,
  `.hdr`, plus EEGLAB `.set`, CTF `.ds`, KIT `.sqd`/`.con`, Neuroscan `.cnt`,
  EGI `.mff`, Persyst `.lay` and GDF `.gdf`.
- Neuroimaging — `.nii`, `.nii.gz`, `.dtseries.nii`, `.ptseries.nii`,
  `.func.gii` with the `nifti` extra; atlas parcellation via `--parcellate` with
  the `parcellate` extra.
- `.xdf` Lab Streaming Layer with the `xdf` extra.
- Blackrock/Neuralynx/Plexon acquisition files with the `neo` extra; `.nwb` with
  the `nwb` extra.
- `.npy`/`.npz` arrays for models that accept raw arrays.

Every run returns embeddings plus provenance (device, preprocessing, checkpoint
hash).

## REST API

```bash
obrian serve            # binds 127.0.0.1:11435
```

Endpoints: `GET /api/models`, `GET /api/models/{id}`,
`POST /api/models/{id}/load`, `POST /api/models/{id}/unload`,
`POST /api/encode`, plus `/api/health` and `/api/version`.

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
obrian version    # -> 0.0.2
obrian list       # installed models
obrian pull biot-six-datasets && obrian run biot-six-datasets -i <your-eeg-file>
```

## Notes

- Weights are **not** bundled — `obrian pull` downloads them per model.
- Some weights and vendored model components carry their own licences (e.g. REVE
  Responsible Use, BrainLM CC BY-NC-ND, LEAF CBCR-1.0, OmniEEG CC BY-NC 4.0);
  check `obrian show <model>` and the vendored NOTICE before redistribution.
- Docs: <https://hieudoanm.github.io/obrian/docs/>
