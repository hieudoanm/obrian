# 00 — Overview

Product vision and scope for `obrian` (`obrian`).

- **What it is:** a local runtime for brain foundation models — a model registry (YAML manifests), a pull/run lifecycle, per-model adapters that wrap each model's original implementation, a `obrian` CLI, a local FastAPI server and a Python SDK — plus a static landing site.
- **Why it exists:** running a brain foundation model today means cloning repos, resolving bespoke dependencies and writing custom checkpoint code. `obrian` gives one consistent interface: discover → pull → run → serve.
- **Surfaces:** `packages/python` (`obrian` package, `obrian` binary), `packages/landing` (Next.js site → GitHub Pages).
- **Scope boundary:** inference runtime only. Not a training framework, not an analysis library, not a replacement for PyTorch/MNE. Model-native execution: adapters wrap upstream implementations; preprocessing is explicit and recorded, never silent.
- **Current model set:** 60 manifests — `universal-brain-base` (Meta; EEG/MEG/iEEG/fMRI/fNIRS), `brainof`, `brainomni-base`, `brainlm`, `reve`, `luna`, and braindecode-family EEG/iEEG models. All `status: experimental`.

| No. | Model | EEG | MEG | iEEG | fMRI | fNIRS |
| --- | --- | --- | --- | --- | --- | --- |
| 01 | `bbl` | - | Supported | - | - | - |
| 02 | `bendr` | Supported | - | - | - | - |
| 03 | `biot-six-datasets` | Supported | - | - | - | - |
| 04 | `biot-prest` | Supported | - | - | - | - |
| 05 | `biot-shhs` | Supported | - | - | - | - |
| 06 | `brainbert` | - | - | Supported | - | - |
| 07 | `brainlm` | - | - | - | Supported | - |
| 08 | `brainof` | Supported | Supported | - | Supported | - |
| 09 | `brainomni-base` | Supported | - | - | - | - |
| 10 | `brainomni-tiny` | Supported | - | - | - | - |
| 11 | `braintokenizer` | Supported | - | - | - | - |
| 12 | `brant` | - | - | Supported | - | - |
| 13 | `cbramod` | Supported | - | - | - | - |
| 14 | `codebrain` | Supported | - | - | - | - |
| 15 | `corteg-small` | - | - | Supported | - | - |
| 16 | `corteg-stanford-pooled` | - | - | Supported | - | - |
| 17 | `diver-01s-tiny` | - | - | Supported | - | - |
| 18 | `diver-1s-small` | - | - | Supported | - | - |
| 19 | `duin` | - | - | Supported | - | - |
| 20 | `eegdino-small` | Supported | - | - | - | - |
| 21 | `eegdino-medium` | Supported | - | - | - | - |
| 22 | `eegpt` | Supported | - | - | - | - |
| 23 | `epint` | Supported | - | - | - | - |
| 24 | `geonirs-base` | - | - | - | - | Supported |
| 25 | `geonirs-large` | - | - | - | - | Supported |
| 26 | `jungmae` | - | - | - | - | Supported |
| 27 | `labram` | Supported | - | - | - | - |
| 28 | `luna` | Supported | - | - | - | - |
| 29 | `mapa` | - | - | Supported | - | - |
| 30 | `megxl` | - | Supported | - | - | - |
| 31 | `mirepnet` | Supported | - | - | - | - |
| 32 | `mtrenirs` | - | - | - | - | Supported |
| 33 | `mvpformer-m-pretrained` | - | - | Supported | - | - |
| 34 | `mvpformer-m-swec` | - | - | Supported | - | - |
| 35 | `mvpformer-s` | - | - | Supported | - | - |
| 36 | `mvpformer-s-fnusa` | - | - | Supported | - | - |
| 37 | `mvpformer-s-mayo` | - | - | Supported | - | - |
| 38 | `mvpformer-s-swec` | - | - | Supported | - | - |
| 39 | `neurorvq` | Supported | - | - | - | - |
| 40 | `pratibha2` | Supported | - | - | - | - |
| 41 | `reve` | Supported | - | - | - | - |
| 42 | `samba-100s` | Supported | - | - | - | - |
| 43 | `samba-2s` | Supported | - | - | - | - |
| 44 | `signal-jepa` | Supported | - | - | - | - |
| 45 | `signal-jepa-without-chans` | Supported | - | - | - | - |
| 46 | `signaljepa-pretrained` | Supported | - | - | - | - |
| 47 | `signaljepa-contextual` | Supported | - | - | - | - |
| 48 | `signaljepa-postlocal` | Supported | - | - | - | - |
| 49 | `signaljepa-prelocal` | Supported | - | - | - | - |
| 50 | `sleepfm` | Supported | - | - | - | - |
| 51 | `sleepfmstager` | Supported | - | - | - | - |
| 52 | `steegformer-base` | Supported | - | - | - | - |
| 53 | `steegformer-large` | Supported | - | - | - | - |
| 54 | `steegformer-largev2` | Supported | - | - | - | - |
| 55 | `steegformer-small` | Supported | - | - | - | - |
| 56 | `universal-brain-base` | Supported | Supported | Supported | Supported | Supported |
| 57 | `universal-brain-small` | Supported | Supported | Supported | Supported | Supported |
| 58 | `universal-brain-tiny` | Supported | Supported | Supported | Supported | Supported |
| 59 | `universal-brain-xtiny` | Supported | Supported | Supported | Supported | Supported |
| 60 | `zuna` | Supported | - | - | - | - |
