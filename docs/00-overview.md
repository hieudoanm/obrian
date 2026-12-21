# 00 — Overview

Product vision and scope for `obrian` (`obrian`).

- **What it is:** a local runtime for brain foundation models — a model registry (YAML manifests), a pull/run lifecycle, per-model adapters that wrap each model's original implementation, a `obrian` CLI, a local FastAPI server and a Python SDK — plus a static landing site.
- **Why it exists:** running a brain foundation model today means cloning repos, resolving bespoke dependencies and writing custom checkpoint code. `obrian` gives one consistent interface: discover → pull → run → serve.
- **Surfaces:** `packages/libs/obrian` (`obrian` package, `obrian` binary), `packages/landing` (Next.js site → GitHub Pages), `packages/apps/desktop/qt` (OBrian Desktop — native PySide6/QML app).
- **Scope boundary:** inference runtime only. Not a training framework, not an analysis library, not a replacement for PyTorch/MNE. Model-native execution: adapters wrap upstream implementations; preprocessing is explicit and recorded, never silent.
- **Current model set:** 90 manifests — `universal-brain-base` (Meta; EEG/MEG/iEEG/fMRI/fNIRS), `brainof`, `brainomni-base`, `brainlm`, `reve`, `luna`, and braindecode-family EEG/iEEG models. All `status: experimental`.

| No. | Model | Family | Subfamily | EEG | MEG | iEEG | fMRI | fNIRS |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | `biot-prest` | braindecode | biot | Supported | - | - | - | - |
| 2 | `biot-shhs` | braindecode | biot | Supported | - | - | - | - |
| 3 | `biot-six-datasets` | braindecode | biot | Supported | - | - | - | - |
| 4 | `brainomni-base` | braindecode | brainomni | Supported | - | - | - | - |
| 5 | `brainomni-tiny` | braindecode | brainomni | Supported | - | - | - | - |
| 6 | `corteg-small` | braindecode | corteg | - | - | Supported | - | - |
| 7 | `corteg-stanford-pooled` | braindecode | corteg | - | - | Supported | - | - |
| 8 | `diver-01s-tiny` | braindecode | diver1 | - | - | Supported | - | - |
| 9 | `diver-1s-small` | braindecode | diver1 | - | - | Supported | - | - |
| 10 | `eegdino-medium` | braindecode | eegdino | Supported | - | - | - | - |
| 11 | `eegdino-small` | braindecode | eegdino | Supported | - | - | - | - |
| 12 | `geonirs-base` | braindecode | geonirs | - | - | - | - | Supported |
| 13 | `geonirs-large` | braindecode | geonirs | - | - | - | - | Supported |
| 14 | `mvpformer-m-pretrained` | braindecode | mvpformer | - | - | Supported | - | - |
| 15 | `mvpformer-m-swec` | braindecode | mvpformer | - | - | Supported | - | - |
| 16 | `mvpformer-s` | braindecode | mvpformer | - | - | Supported | - | - |
| 17 | `mvpformer-s-fnusa` | braindecode | mvpformer | - | - | Supported | - | - |
| 18 | `mvpformer-s-mayo` | braindecode | mvpformer | - | - | Supported | - | - |
| 19 | `mvpformer-s-swec` | braindecode | mvpformer | - | - | Supported | - | - |
| 20 | `samba-100s` | braindecode | samba | Supported | - | - | - | - |
| 21 | `samba-2s` | braindecode | samba | Supported | - | - | - | - |
| 22 | `signal-jepa` | braindecode | signaljepa | Supported | - | - | - | - |
| 23 | `signal-jepa-without-chans` | braindecode | signaljepa | Supported | - | - | - | - |
| 24 | `signaljepa-contextual` | braindecode | signaljepa | Supported | - | - | - | - |
| 25 | `signaljepa-postlocal` | braindecode | signaljepa | Supported | - | - | - | - |
| 26 | `signaljepa-prelocal` | braindecode | signaljepa | Supported | - | - | - | - |
| 27 | `signaljepa-pretrained` | braindecode | signaljepa | Supported | - | - | - | - |
| 28 | `steegformer-base` | braindecode | steegformer | Supported | - | - | - | - |
| 29 | `steegformer-large` | braindecode | steegformer | Supported | - | - | - | - |
| 30 | `steegformer-largev2` | braindecode | steegformer | Supported | - | - | - | - |
| 31 | `steegformer-small` | braindecode | steegformer | Supported | - | - | - | - |
| 32 | `bbl` | braindecode | - | - | Supported | - | - | - |
| 33 | `bendr` | braindecode | - | Supported | - | - | - | - |
| 34 | `brainbert` | braindecode | - | - | - | Supported | - | - |
| 35 | `braintokenizer` | braindecode | - | Supported | - | - | - | - |
| 36 | `brant` | braindecode | - | - | - | Supported | - | - |
| 37 | `cbramod` | braindecode | - | Supported | - | - | - | - |
| 38 | `codebrain` | braindecode | - | Supported | - | - | - | - |
| 39 | `duin` | braindecode | - | - | - | Supported | - | - |
| 40 | `eegpt` | braindecode | - | Supported | - | - | - | - |
| 41 | `epint` | braindecode | - | Supported | - | - | - | - |
| 42 | `jungmae` | braindecode | - | - | - | - | - | Supported |
| 43 | `labram` | braindecode | - | Supported | - | - | - | - |
| 44 | `mapa` | braindecode | - | - | - | Supported | - | - |
| 45 | `megxl` | braindecode | - | - | Supported | - | - | - |
| 46 | `mirepnet` | braindecode | - | Supported | - | - | - | - |
| 47 | `mtrenirs` | braindecode | - | - | - | - | - | Supported |
| 48 | `neurorvq` | braindecode | - | Supported | - | - | - | - |
| 49 | `pratibha2` | braindecode | - | Supported | - | - | - | - |
| 50 | `sleepfm` | braindecode | - | Supported | - | - | - | - |
| 51 | `sleepfmstager` | braindecode | - | Supported | - | - | - | - |
| 52 | `zuna` | braindecode | - | Supported | - | - | - | - |
| 53 | `brainof` | brainof | - | Supported | Supported | - | Supported | - |
| 54 | `brainof-large` | brainof | - | Supported | Supported | - | Supported | - |
| 55 | `eeg-vjepa-vit-b` | eegvjepa | - | Supported | - | - | - | - |
| 56 | `eeg-vjepa-vit-m` | eegvjepa | - | Supported | - | - | - | - |
| 57 | `universal-brain-base` | facebook | - | Supported | Supported | Supported | Supported | Supported |
| 58 | `universal-brain-small` | facebook | - | Supported | Supported | Supported | Supported | Supported |
| 59 | `universal-brain-tiny` | facebook | - | Supported | Supported | Supported | Supported | Supported |
| 60 | `universal-brain-xtiny` | facebook | - | Supported | Supported | Supported | Supported | Supported |
| 61 | `fbert-1m` | fbert | - | - | - | - | Supported | - |
| 62 | `fbert-8m` | fbert | - | - | - | - | Supported | - |
| 63 | `luna` | luna | - | Supported | - | - | - | - |
| 64 | `luna-huge` | luna | - | Supported | - | - | - | - |
| 65 | `luna-large` | luna | - | Supported | - | - | - | - |
| 66 | `neuralace-codec` | neuralace-eeg | - | Supported | - | - | - | - |
| 67 | `neuralace-eeg` | neuralace-eeg | - | Supported | - | - | - | - |
| 68 | `neuralace-eeg-raw` | neuralace-eeg | - | Supported | - | - | - | - |
| 69 | `neurolm-b` | neurolm | - | Supported | - | - | - | - |
| 70 | `neurolm-l` | neurolm | - | Supported | - | - | - | - |
| 71 | `neurolm-xl` | neurolm | - | Supported | - | - | - | - |
| 72 | `brain-jepa` | - | - | - | - | - | Supported | - |
| 73 | `braindit` | - | - | - | - | - | Supported | - |
| 74 | `braingfm` | - | - | - | - | - | Supported | - |
| 75 | `brainlm` | - | - | - | - | - | Supported | - |
| 76 | `brainpro` | - | - | Supported | - | - | - | - |
| 77 | `brainsemantoks` | - | - | - | - | - | Supported | - |
| 78 | `cortexmae` | - | - | - | - | - | Supported | - |
| 79 | `eeg-x` | - | - | Supported | - | - | - | - |
| 80 | `fmri-lm` | - | - | - | - | - | Supported | - |
| 81 | `meggpt` | - | - | - | Supported | - | - | - |
| 82 | `mendr` | - | - | Supported | - | Supported | - | - |
| 83 | `neuro-gpt` | - | - | Supported | - | - | - | - |
| 84 | `neurostorm` | - | - | - | - | - | Supported | - |
| 85 | `omnifmri` | - | - | - | - | - | Supported | - |
| 86 | `panluna` | - | - | Supported | - | - | - | - |
| 87 | `popt` | - | - | - | - | Supported | - | - |
| 88 | `reve` | - | - | Supported | - | - | - | - |
| 89 | `spera-eeg` | - | - | Supported | - | - | - | - |
| 90 | `spotr` | - | - | Supported | - | Supported | - | - |
| **Total** | **90 models** | - | - | **57** | **9** | **21** | **17** | **8** |
