# Examples

Runnable Jupyter notebooks — one per model supported by [`obrian`](../../packages/python). Each notebook generates its own synthetic input, loads the model through `BrainRuntime` (the same code path as `obrian run`) and prints the embedding shape/dtype plus provenance.

## Setup

```bash
cd examples/models
uv sync
```

This installs the runtime from `../../packages/python` with all model extras (hf, models, braindecode, universal-brain, brainof, brainlm) plus Jupyter.

Pull the checkpoints first (one-time, ~13 GB total into `~/.obrian/models/`):

```bash
for m in universal-brain-base brainof brainomni-base labram cbramod biot-six-datasets bendr \
         brainbert brant brainlm reve luna eegpt codebrain neurorvq \
         eegdino-small eegdino-medium epint; do
  uv run obrian pull "$m"
done
```

## Run

```bash
uv run jupyter lab            # interactive
```

Re-execute every notebook headlessly:

```bash
uv run jupyter nbconvert --to notebook --execute --inplace *.ipynb
```

## Notebooks

`all.ipynb` encodes the same EEG recording with every EEG-capable model and compares shapes plus cross-model cosine similarity. The per-model notebooks live in `single/`. `sdk-tour.ipynb` exercises the v0.2 SDK surface end-to-end (recordings, transforms, batch, dataset, pipeline, comparator) on real weights.

| Notebook | Model | Input | Expected output |
| --- | --- | --- | --- |
| `single/bbl.ipynb` | MEG, 306-ch Elekta / 0.5 s | synthetic MEG `.fif` | `(windows, 512, 4)` |
| `single/bendr.ipynb` | EEG, 20 ch / 4 s windows | synthetic EEG `.fif` | `(windows, 512)` |
| `single/biot-prest.ipynb` | EEG, 16 ch / 5 s windows | synthetic EEG `.fif` | `(windows, 256)` |
| `single/biot-shhs.ipynb` | EEG, 18 ch / 5 s windows | synthetic EEG `.fif` | `(windows, 256)` |
| `single/biot-six-datasets.ipynb` | EEG, 18 ch / 5 s windows | synthetic EEG `.fif` | `(windows, 256)` |
| `single/brainbert.ipynb` | iEEG, any channels | synthetic sEEG `.fif` | `(windows, 768)` |
| `single/brainlm.ipynb` | fMRI, A424 parcels | synthetic `(424, T)` `.npy` | `(windows, 768)` |
| `single/brainof.ipynb` | Brain-OF, any channel count (47.5M) | synthetic EEG `.fif` | `(windows, 256)` |
| `single/brainomni-base.ipynb` | EEG, montage-adaptive | synthetic EEG `.fif` | `(windows, 8192)` |
| `single/brainomni-tiny.ipynb` | EEG, montage-adaptive (tiny variant) | synthetic EEG `.fif` | `(windows, 4096)` |
| `single/braintokenizer.ipynb` | EEG, 19-ch montage / 2 s | synthetic EEG `.fif` | `(windows, 16, 8, 256)` |
| `single/brant.ipynb` | iEEG, 16 ch / 90 s windows | synthetic sEEG `.fif` | `(windows, 2048)` |
| `single/cbramod.ipynb` | EEG, 19 ch / 30 s windows | synthetic EEG `.fif` | `(windows, 200)` |
| `single/codebrain.ipynb` | EEG, 19 ch / 30 s windows | synthetic EEG `.fif` | `(windows, 200)` |
| `single/corteg-small.ipynb` | iEEG, 8 ch + locs / 1 s | synthetic iEEG `.fif` | `(windows, 64, 512)` |
| `single/corteg-stanford-pooled.ipynb` | iEEG, 8 ch + locs / 1 s | synthetic iEEG `.fif` | `(windows, 64, 512)` |
| `single/diver-01s-tiny.ipynb` | iEEG, any montage + locs / 1 s | synthetic iEEG `.fif` | `(windows, 256)` |
| `single/diver-1s-small.ipynb` | iEEG, any montage + locs / 2 s | synthetic iEEG `.fif` | `(windows, 512)` |
| `single/duin.ipynb` | iEEG, 10 ch / 3 s windows | synthetic iEEG `.fif` | `(windows, 4800)` |
| `single/eegdino-medium.ipynb` | EEG, 19 ch / 5 s windows | synthetic EEG `.fif` | `(windows, 512)` |
| `single/eegdino-small.ipynb` | EEG, 19 ch / 5 s windows | synthetic EEG `.fif` | `(windows, 200)` |
| `single/eegpt.ipynb` | EEG, 62-ch fixed montage | synthetic EEG `.fif` | `(windows, 2048)` |
| `single/epint.ipynb` | EEG, any channels / 12 s windows | synthetic EEG `.fif` | `(windows, 512)` |
| `single/geonirs-base.ipynb` | fNIRS, 20 HbO/HbR pairs / 30 s | synthetic fNIRS `.fif` | `(windows, 30720)` |
| `single/geonirs-large.ipynb` | fNIRS, 20 HbO/HbR pairs / 30 s | synthetic fNIRS `.fif` | `(windows, 61440)` |
| `single/jungmae.ipynb` | fNIRS, 20 HbO/HbR pairs / 12 s | synthetic `.npy` + sidecar | `(windows, 23040)` |
| `single/labram.ipynb` | EEG, canonical 10-10 names | synthetic EEG `.fif` | `(windows, 200)` |
| `single/luna.ipynb` | EEG, topology-agnostic | synthetic EEG `.fif` | `(1, patches, 256)` |
| `single/mapa.ipynb` | iEEG, 4 ch / 1 s windows | synthetic iEEG `.fif` | `(windows, 1536)` |
| `single/megxl.ipynb` | MEG, 306-ch Neuromag / 150 s | synthetic MEG `.fif` | `(1, 156672)` |
| `single/mirepnet.ipynb` | EEG, 45-ch motor montage / 4 s | synthetic EEG `.fif` | `(windows, 256)` |
| `single/mtrenirs.ipynb` | fNIRS, 20 HbO/HbR pairs / 10 s | synthetic fNIRS `.fif` | `(windows, 5120)` |
| `single/mvpformer-m-pretrained.ipynb` | iEEG, 32 ch / 20 s windows | synthetic iEEG `.fif` | `(windows, 2048)` |
| `single/mvpformer-m-swec.ipynb` | iEEG, 32 ch / 20 s windows | synthetic iEEG `.fif` | `(windows, 2048)` |
| `single/mvpformer-s-fnusa.ipynb` | iEEG, 32 ch / 20 s windows | synthetic iEEG `.fif` | `(windows, 768)` |
| `single/mvpformer-s-mayo.ipynb` | iEEG, 32 ch / 20 s windows | synthetic iEEG `.fif` | `(windows, 768)` |
| `single/mvpformer-s-swec.ipynb` | iEEG, 32 ch / 20 s windows | synthetic iEEG `.fif` | `(windows, 768)` |
| `single/mvpformer-s.ipynb` | iEEG, 32 ch / 20 s windows | synthetic iEEG `.fif` | `(windows, 768)` |
| `single/neurorvq.ipynb` | EEG, 19 ch / 4 s windows | synthetic EEG `.fif` | `(windows, 60800)` |
| `single/pratibha2.ipynb` | EEG, 19-ch montage / 5 s | synthetic EEG `.fif` | `(windows, 512)` |
| `single/reve.ipynb` | EEG, electrode positions | synthetic EEG `.fif` | `(1, ch, patches, 512)` |
| `single/samba-100s.ipynb` | EEG, 94-ch montage / 100 s | synthetic EEG `.fif` | `(1, 256)` |
| `single/samba-2s.ipynb` | EEG, 94-ch montage / 2 s | synthetic EEG `.fif` | `(windows, 256)` |
| `single/signal-jepa-without-chans.ipynb` | EEG, 19-ch montage / 2 s | synthetic EEG `.fif` | `(windows, 19, 64)` |
| `single/signal-jepa.ipynb` | EEG, 62-ch pretrain montage / 2 s | synthetic EEG `.fif` | `(windows, 62, 64)` |
| `single/signaljepa-contextual.ipynb` | EEG, 19-ch montage / 2 s | synthetic EEG `.fif` | `(windows, 19, 64)` |
| `single/signaljepa-postlocal.ipynb` | EEG, any channels / 2 s | synthetic EEG `.fif` | `(windows, 19, 64)` |
| `single/signaljepa-prelocal.ipynb` | EEG, 19-ch montage / 2 s | synthetic EEG `.fif` | `(windows, 64)` |
| `single/signaljepa-pretrained.ipynb` | EEG, 19-ch montage / 2 s | synthetic EEG `.fif` | `(windows, 64)` |
| `single/sleepfm.ipynb` | EEG, 4 ch / 30 s windows | synthetic EEG `.fif` | `(windows, 128)` |
| `single/sleepfmstager.ipynb` | EEG staging head, 4 ch / 30 s | synthetic EEG `.fif` | `(windows, 128)` |
| `single/steegformer-base.ipynb` | EEG, 22 ch / ~7.8 s windows | synthetic EEG `.fif` | `(windows, 768)` |
| `single/steegformer-large.ipynb` | EEG, 22 ch / ~7.8 s windows | synthetic EEG `.fif` | `(windows, 1024)` |
| `single/steegformer-largev2.ipynb` | EEG, 22 ch / ~7.8 s windows | synthetic EEG `.fif` | `(windows, 1024)` |
| `single/steegformer-small.ipynb` | EEG, 22 ch / ~7.8 s windows | synthetic EEG `.fif` | `(windows, 512)` |
| `single/universal-brain-base.ipynb` | EEG/MEG/iEEG/fMRI/fNIRS encoder (85M) | synthetic EEG `.fif` | `(windows, ch×patches, 768)` |
| `single/universal-brain-small.ipynb` | EEG, any channels / 8 s | synthetic EEG `.fif` | `(1, 544, 384)` |
| `single/universal-brain-tiny.ipynb` | EEG, any channels / 8 s | synthetic EEG `.fif` | `(1, 544, 192)` |
| `single/universal-brain-xtiny.ipynb` | EEG, any channels / 8 s | synthetic EEG `.fif` | `(1, 544, 128)` |
| `single/zuna.ipynb` | EEG, 19-ch montage / 1.5 s | synthetic EEG `.fif` | `(windows, 19, 32)` |

Generated inputs land in `data/` (or `single/data/` for the per-model notebooks) (gitignored). Swap the path for a real recording — see `../../packages/landing/docs/examples/<model>.md` for each model's input contract.
