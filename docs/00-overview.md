# 00 — Overview

Product vision and scope for `obrian` (`obrian`).

- **What it is:** a local runtime for brain foundation models — a model registry (YAML manifests), a pull/run lifecycle, per-model adapters that wrap each model's original implementation, a `obrian` CLI, a local FastAPI server and a Python SDK — plus a static landing site.
- **Why it exists:** running a brain foundation model today means cloning repos, resolving bespoke dependencies and writing custom checkpoint code. `obrian` gives one consistent interface: discover → pull → run → serve.
- **Surfaces:** `packages/libs/obrian` (`obrian` package, `obrian` binary), `packages/landing` (Next.js site → GitHub Pages), `packages/apps/desktop/qt` (OBrian Desktop — native PySide6/QML app).
- **Scope boundary:** inference runtime only. Not a training framework, not an analysis library, not a replacement for PyTorch/MNE. Model-native execution: adapters wrap upstream implementations; preprocessing is explicit and recorded, never silent.
- **Current model set:** 100 manifests — `universal-brain-base` (Meta; EEG/MEG/iEEG/fMRI/fNIRS), `brainof`, `brainomni-base`, `brainlm`, `reve*`, `luna`, `barista-coords`, and braindecode-family EEG/iEEG models. All `status: experimental`.

| No. | Model | Family | Subfamily | EEG | MEG | iEEG | fMRI | fNIRS |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | `barista-coords` | braindecode | barista | - | - | Supported | - | - |
| 2 | `biot-prest` | braindecode | biot | Supported | - | - | - | - |
| 3 | `biot-shhs` | braindecode | biot | Supported | - | - | - | - |
| 4 | `biot-six-datasets` | braindecode | biot | Supported | - | - | - | - |
| 5 | `brainomni-base` | braindecode | brainomni | Supported | - | - | - | - |
| 6 | `brainomni-tiny` | braindecode | brainomni | Supported | - | - | - | - |
| 7 | `corteg-small` | braindecode | corteg | - | - | Supported | - | - |
| 8 | `corteg-stanford-pooled` | braindecode | corteg | - | - | Supported | - | - |
| 9 | `diver-01s-tiny` | braindecode | diver1 | - | - | Supported | - | - |
| 10 | `diver-1s-small` | braindecode | diver1 | - | - | Supported | - | - |
| 11 | `eegdino-medium` | braindecode | eegdino | Supported | - | - | - | - |
| 12 | `eegdino-small` | braindecode | eegdino | Supported | - | - | - | - |
| 13 | `geonirs-base` | braindecode | geonirs | - | - | - | - | Supported |
| 14 | `geonirs-large` | braindecode | geonirs | - | - | - | - | Supported |
| 15 | `mvpformer-m-pretrained` | braindecode | mvpformer | - | - | Supported | - | - |
| 16 | `mvpformer-m-swec` | braindecode | mvpformer | - | - | Supported | - | - |
| 17 | `mvpformer-s` | braindecode | mvpformer | - | - | Supported | - | - |
| 18 | `mvpformer-s-fnusa` | braindecode | mvpformer | - | - | Supported | - | - |
| 19 | `mvpformer-s-mayo` | braindecode | mvpformer | - | - | Supported | - | - |
| 20 | `mvpformer-s-swec` | braindecode | mvpformer | - | - | Supported | - | - |
| 21 | `samba-100s` | braindecode | samba | Supported | - | - | - | - |
| 22 | `samba-2s` | braindecode | samba | Supported | - | - | - | - |
| 23 | `signal-jepa` | braindecode | signaljepa | Supported | - | - | - | - |
| 24 | `signal-jepa-without-chans` | braindecode | signaljepa | Supported | - | - | - | - |
| 25 | `signaljepa-contextual` | braindecode | signaljepa | Supported | - | - | - | - |
| 26 | `signaljepa-postlocal` | braindecode | signaljepa | Supported | - | - | - | - |
| 27 | `signaljepa-prelocal` | braindecode | signaljepa | Supported | - | - | - | - |
| 28 | `signaljepa-pretrained` | braindecode | signaljepa | Supported | - | - | - | - |
| 29 | `steegformer-base` | braindecode | steegformer | Supported | - | - | - | - |
| 30 | `steegformer-large` | braindecode | steegformer | Supported | - | - | - | - |
| 31 | `steegformer-largev2` | braindecode | steegformer | Supported | - | - | - | - |
| 32 | `steegformer-small` | braindecode | steegformer | Supported | - | - | - | - |
| 33 | `bbl` | braindecode | - | - | Supported | - | - | - |
| 34 | `bendr` | braindecode | - | Supported | - | - | - | - |
| 35 | `brainbert` | braindecode | - | - | - | Supported | - | - |
| 36 | `braintokenizer` | braindecode | - | Supported | - | - | - | - |
| 37 | `brant` | braindecode | - | - | - | Supported | - | - |
| 38 | `cbramod` | braindecode | - | Supported | - | - | - | - |
| 39 | `codebrain` | braindecode | - | Supported | - | - | - | - |
| 40 | `duin` | braindecode | - | - | - | Supported | - | - |
| 41 | `eegpt` | braindecode | - | Supported | - | - | - | - |
| 42 | `epint` | braindecode | - | Supported | - | - | - | - |
| 43 | `jungmae` | braindecode | - | - | - | - | - | Supported |
| 44 | `labram` | braindecode | - | Supported | - | - | - | - |
| 45 | `labram-braindecode` | braindecode | labram | Supported | - | - | - | - |
| 46 | `mapa` | braindecode | - | - | - | Supported | - | - |
| 47 | `megxl` | braindecode | - | - | Supported | - | - | - |
| 48 | `mirepnet` | braindecode | - | Supported | - | - | - | - |
| 49 | `mtrenirs` | braindecode | - | - | - | - | - | Supported |
| 50 | `neurorvq` | braindecode | - | Supported | - | - | - | - |
| 51 | `pratibha2` | braindecode | - | Supported | - | - | - | - |
| 52 | `sleepfm` | braindecode | - | Supported | - | - | - | - |
| 53 | `sleepfmstager` | braindecode | - | Supported | - | - | - | - |
| 54 | `zuna` | braindecode | - | Supported | - | - | - | - |
| 55 | `brainof` | brainof | - | Supported | Supported | - | Supported | - |
| 56 | `brainof-large` | brainof | - | Supported | Supported | - | Supported | - |
| 57 | `eeg-vjepa-vit-b` | eegvjepa | - | Supported | - | - | - | - |
| 58 | `eeg-vjepa-vit-m` | eegvjepa | - | Supported | - | - | - | - |
| 59 | `universal-brain-base` | facebook | - | Supported | Supported | Supported | Supported | Supported |
| 60 | `universal-brain-small` | facebook | - | Supported | Supported | Supported | Supported | Supported |
| 61 | `universal-brain-tiny` | facebook | - | Supported | Supported | Supported | Supported | Supported |
| 62 | `universal-brain-xtiny` | facebook | - | Supported | Supported | Supported | Supported | Supported |
| 63 | `fbert-1m` | fbert | - | - | - | - | Supported | - |
| 64 | `fbert-8m` | fbert | - | - | - | - | Supported | - |
| 65 | `luna` | luna | - | Supported | - | - | - | - |
| 66 | `luna-huge` | luna | - | Supported | - | - | - | - |
| 67 | `luna-large` | luna | - | Supported | - | - | - | - |
| 68 | `neuralace-codec` | neuralace-eeg | - | Supported | - | - | - | - |
| 69 | `neuralace-eeg` | neuralace-eeg | - | Supported | - | - | - | - |
| 70 | `neuralace-eeg-raw` | neuralace-eeg | - | Supported | - | - | - | - |
| 71 | `neurolm-b` | neurolm | - | Supported | - | - | - | - |
| 72 | `neurolm-l` | neurolm | - | Supported | - | - | - | - |
| 73 | `neurolm-xl` | neurolm | - | Supported | - | - | - | - |
| 74 | `brain-jepa` | - | - | - | - | - | Supported | - |
| 75 | `braindit` | - | - | - | - | - | Supported | - |
| 76 | `braingfm` | - | - | - | - | - | Supported | - |
| 77 | `brainlm` | - | - | - | - | - | Supported | - |
| 78 | `brainpro` | - | - | Supported | - | - | - | - |
| 79 | `brainsemantoks` | - | - | - | - | - | Supported | - |
| 80 | `cortexmae` | - | - | - | - | - | Supported | - |
| 81 | `cortexmae-a424` | - | - | - | - | - | Supported | - |
| 82 | `cortexmae-schaefer1000` | - | - | - | - | - | Supported | - |
| 83 | `cortexmae-schaefer400-seed2` | - | - | - | - | - | Supported | - |
| 84 | `eeg-x` | - | - | Supported | - | - | - | - |
| 85 | `eeg-x-dreamer` | - | - | Supported | - | - | - | - |
| 86 | `eeg-x-stew` | - | - | Supported | - | - | - | - |
| 87 | `eeg-x-tuev` | - | - | Supported | - | - | - | - |
| 88 | `fmri-lm` | - | - | - | - | - | Supported | - |
| 89 | `meggpt` | - | - | - | Supported | - | - | - |
| 90 | `mendr` | - | - | Supported | - | Supported | - | - |
| 91 | `neuro-gpt` | - | - | Supported | - | - | - | - |
| 92 | `neurostorm` | - | - | - | - | - | Supported | - |
| 93 | `omnifmri` | - | - | - | - | - | Supported | - |
| 94 | `panluna` | - | - | Supported | - | - | - | - |
| 95 | `popt` | - | - | - | - | Supported | - | - |
| 96 | `reve` | - | - | Supported | - | - | - | - |
| 97 | `reve-large` | - | - | Supported | - | - | - | - |
| 98 | `reve-small` | - | - | Supported | - | - | - | - |
| 99 | `spera-eeg` | - | - | Supported | - | - | - | - |
| 100 | `spotr` | - | - | Supported | - | Supported | - | - |
| **Total** | **100 models** | - | - | **63** | **9** | **22** | **20** | **8** |
