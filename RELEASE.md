# OBrian

Run brain foundation models locally — the omni runtime for open brain foundation models. Discover, pull and run open brain models on your own EEG, MEG, iEEG, fMRI and fNIRS recordings.

One runtime behind a CLI (`obrian`), a Python SDK (`BrainRuntime` / `BrainClient`) and a local REST API (`obrian serve`). The legacy `obr` command remains as a compatibility alias.

## Install

Not on PyPI yet — install from the release assets on this page. `uv` is the recommended installer: it puts `obrian` in an isolated environment with its own Python, no venv or system changes needed.

**Release policy:** `latest` is a rolling release rebuilt on every `master` push — use it for `uv tool install`. Versioned `vX.Y.Z` tags produce immutable GitHub releases with versioned assets; they are never overwritten.

**Source tarball** (stable URL):

```bash
uv tool install 'obrian @ https://github.com/hieudoanm/obrian/releases/download/latest/obrian.tar.gz'
```

**Versioned source sdist**:

```bash
uv tool install 'obrian @ https://github.com/hieudoanm/obrian/releases/download/v0.0.1/obrian-0.0.1.tar.gz'
```

**Wheel** (prebuilt, pure Python — filename carries the version):

```bash
uv tool install 'obrian @ https://github.com/hieudoanm/obrian/releases/download/v0.0.1/obrian-0.0.1-py3-none-any.whl'
```

Or download an asset and install the local file: `uv tool install ./obrian.tar.gz`.

Requires Python ≥ 3.12 (`uv` fetches one automatically if needed).

## Optional extras

The base install is lightweight. Add the extras you need at install time:

```bash
# most models (torch + mne + numpy)
uv tool install 'obrian[models] @ https://github.com/hieudoanm/obrian/releases/download/latest/obrian.tar.gz'

# everything: all model backends + REST API + SDK client
uv tool install 'obrian[models,braindecode,universal-brain-base,brainof,brainlm,serve,sdk] @ https://github.com/hieudoanm/obrian/releases/download/latest/obrian.tar.gz'
```

Extras: `models` (torch/mne/numpy), `braindecode` (BIOT, CBraMod, BENDR, LaBraM, REVE, LUNA), `universal-brain-base`, `brainof`, `brainlm`, `serve` (REST API), `sdk` (HTTP client), `hf` (model downloads).

Using `obrian` as a library inside a project instead? Add it as a dependency:

```bash
uv add 'obrian[models,sdk] @ https://github.com/hieudoanm/obrian/releases/download/latest/obrian.tar.gz'
```

## Supported models (60)

| No. | Model | Modality | Notes |
| --- | --- | --- | --- |
| 01 | `bbl` | MEG | 306-ch Elekta FIF order, 250 Hz, 0.5 s windows |
| 02 | `bendr` | EEG | 20 ch, 4 s windows |
| 03 | `biot-six-datasets` | EEG | 18 ch, 5 s windows |
| 04 | `biot-prest` | EEG | BIOT/PREST variant, 16 ch, 200 Hz, 5 s |
| 05 | `biot-shhs` | EEG | BIOT/SHHS+PREST variant, 18 ch, 5 s |
| 06 | `brainbert` | iEEG | 2048 Hz, any channels |
| 07 | `brainlm` | fMRI | A424-parcel `.npy` input |
| 08 | `brainof` | EEG, MEG, fMRI | any channel count |
| 09 | `brainomni-base` | EEG | needs electrode positions |
| 10 | `brainomni-tiny` | EEG | BrainOmni compact variant, 256 Hz, 2 s |
| 11 | `braintokenizer` | EEG | BrainOmni stage-1 VQ tokenizer, 19 ch, 256 Hz, 2 s |
| 12 | `brant` | iEEG | 16 ch, 90 s windows |
| 13 | `cbramod` | EEG | 19 ch, 30 s windows |
| 14 | `codebrain` | EEG | 19 ch, 200 Hz, 30 s windows |
| 15 | `corteg-small` | iEEG | CORTEG-Small; 8 ch, 128 Hz, 1 s, positions from locs |
| 16 | `corteg-stanford-pooled` | iEEG | CORTEG Stanford pooled (finger flexion); same contract |
| 17 | `diver-01s-tiny` | iEEG | DIVER-1 0.1s Tiny; any montage, 500 Hz, 1 s |
| 18 | `diver-1s-small` | iEEG | DIVER-1 1s Small (joint iEEG/EEG upstream); any montage, 500 Hz, 2 s |
| 19 | `duin` | iEEG | sEEG speech, 10 ch, 1000 Hz, 3 s |
| 20 | `eegdino-small` | EEG | 19 ch, 200 Hz, 5 s windows (small) |
| 21 | `eegdino-medium` | EEG | 19 ch, 200 Hz, 5 s windows (medium) |
| 22 | `eegpt` | EEG | 62 ch fixed montage, 256 Hz, 4 s |
| 23 | `epint` | EEG | any channels, 256 Hz, 12 s windows |
| 24 | `geonirs-base` | fNIRS | any HbO/HbR pairs, 5 Hz, 30 s, geometry from locs |
| 25 | `geonirs-large` | fNIRS | GeoNIRS-Large; any HbO/HbR pairs, 5 Hz, 30 s, geometry from locs |
| 26 | `jungmae` | fNIRS | 40 ch (20 HbO/HbR pairs), 5 Hz, 12 s |
| 27 | `labram` | EEG | canonical 10-10 names |
| 28 | `luna` | EEG | topology-agnostic |
| 29 | `mapa` | iEEG | 4 ch, 2048 Hz, 1 s windows |
| 30 | `megxl` | MEG | 306-ch Neuromag, 50 Hz, 150 s windows |
| 31 | `mirepnet` | EEG | 45 ch motor-area montage, 250 Hz, 4 s |
| 32 | `mtrenirs` | fNIRS | MtReNIRS; any HbO/HbR pairs, 10 Hz, 10 s, coords+chromophore from locs |
| 33 | `mvpformer-m-pretrained` | iEEG | MVPFormer-M (2048-d, 24 layers), same contract |
| 34 | `mvpformer-m-swec` | iEEG | MVPFormer-M SWEC variant, same contract |
| 35 | `mvpformer-s` | iEEG | 32 ch, 512 Hz, 20 s windows |
| 36 | `mvpformer-s-fnusa` | iEEG | MVPFormer-S FNUSE variant, same contract |
| 37 | `mvpformer-s-mayo` | iEEG | MVPFormer-S MAYO variant, same contract |
| 38 | `mvpformer-s-swec` | iEEG | MVPFormer-S SWEC variant, 32 ch, 512 Hz, 20 s |
| 39 | `neurorvq` | EEG | 19 ch, 200 Hz, 4 s windows (CC BY-NC) |
| 40 | `pratibha2` | EEG | 19-ch montage, 200 Hz, 5 s |
| 41 | `reve` | EEG | electrode positions, arbitrary montages |
| 42 | `samba-100s` | EEG | SAMBA-100s, 94-ch montage, 128 Hz, 100 s |
| 43 | `samba-2s` | EEG | SAMBA-2s, 94-ch montage, 128 Hz, 2 s |
| 44 | `signal-jepa` | EEG | 62-ch pretrain-aligned montage, 128 Hz, 2 s |
| 45 | `signal-jepa-without-chans` | EEG | channel-agnostic, fixed 19-ch montage, 128 Hz, 2 s |
| 46 | `signaljepa-pretrained` | EEG | 19-ch montage, 128 Hz, 2 s windows |
| 47 | `signaljepa-contextual` | EEG | Signal-JEPA Contextual arch; fixed 19-ch, 128 Hz, 2 s |
| 48 | `signaljepa-postlocal` | EEG | Signal-JEPA PostLocal arch; any channels, 128 Hz, 2 s |
| 49 | `signaljepa-prelocal` | EEG | Signal-JEPA PreLocal variant |
| 50 | `sleepfm` | EEG | PSG encoder (EEG path), 128 Hz, 30 s, 4 ch |
| 51 | `sleepfmstager` | EEG | SleepFM + staging head, 4 ch, 30 s |
| 52 | `steegformer-base` | EEG | 85M variant, same contract |
| 53 | `steegformer-large` | EEG | 302M variant, same contract |
| 54 | `steegformer-largev2` | EEG | 302M, 256-slot vocab |
| 55 | `steegformer-small` | EEG | MAE transformer, 22 ch, 128 Hz, ~7.8 s |
| 56 | `universal-brain-base` | EEG/MEG/iEEG/fNIRS/fMRI | 85M, file-path input |
| 57 | `universal-brain-small` | EEG/MEG/iEEG/fNIRS/fMRI | Universal Brain Small size; same upstream pipeline |
| 58 | `universal-brain-tiny` | EEG/MEG/iEEG/fNIRS/fMRI | Universal Brain Tiny size; same upstream pipeline |
| 59 | `universal-brain-xtiny` | EEG/MEG/iEEG/fNIRS/fMRI | Universal Brain XTiny size; same upstream pipeline |
| 60 | `zuna` | EEG | ZUNA1.1; fixed 19-ch, 256 Hz, 1.5 s |

Verification is per modality. `examples/models/single/` notebooks run real inference on Apple Silicon MPS for one modality per model (`eeg` for most, `ieeg` for brainbert/brant/mvpformer-_/duin/mapa, `fmri` for brainlm, `meg` for megxl/bbl, `fnirs` for jungmae/geonirs-base/geonirs-large/mtrenirs, `ieeg` for corteg-_/diver-_, `eeg` for signaljepa-contextual/postlocal/zuna/universal-brain-_) — all 60 adapters have executed notebooks. Other modalities are implemented and covered by weight-free tests but are not inference-verified: Universal Brain EEG does not imply MEG/iEEG/fNIRS/fMRI; Brain-OF EEG does not imply MEG/fMRI. BrainOmni publishes MEG upstream but the v0.1 adapter implements EEG only. CPU and CUDA are supported but not hardware-verified. Run `obrian inspect <model> --json` for the per-modality `verification` block.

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
