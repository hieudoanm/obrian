# Examples

Runnable Python scripts — one per model supported by
[`obrian`](../../packages/libs/obrian). Each script generates its own synthetic
input, loads the model through `BrainRuntime` (the same code path as
`obrian run`) and prints the embedding shape/dtype plus provenance.

## Setup

```bash
cd examples/models
uv sync
```

This installs the runtime from `../../packages/libs/obrian` with all model
extras (every `obrian` model-family extra — see `pyproject.toml`) plus Jupyter.

Pull the checkpoints first (one-time, tens of GB total into
`~/.obrian/models/`):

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

Run the per-model scripts headlessly (device via
`OBRIAN_DEVICE=auto|cpu|mps|cuda[:N]`, default `auto`):

```bash
for f in $(find single -name '*.py' | sort); do uv run python "$f"; done
uv run python single/braindecode/bbl.py   # run one directly
```

Re-execute the two top-level notebooks headlessly:

```bash
uv run jupyter nbconvert --to notebook --execute --inplace all.ipynb sdk-tour.ipynb
```

## Examples

`all.ipynb` encodes the same EEG recording with every EEG-capable model and
compares shapes plus cross-model cosine similarity. The per-model scripts live
in `single/`, grouped into family folders mirroring
`packages/libs/obrian/src/obrian/manifests/` (`braindecode/`, `facebook/`,
`brainof/`, `eegvjepa/`, `fbert/`, `luna/`, `neuralace-eeg/`, `neurolm/`;
single-model families stay at the `single/` root). Inside `braindecode/`,
multi-checkpoint lineages are nested one level deeper by adapter (`biot/`,
`brainomni/`, `corteg/`, `diver1/`, `eegdino/`, `geonirs/`, `mvpformer/`,
`samba/`, `signaljepa/`, `steegformer/`). `sdk-tour.ipynb` exercises the v0.2
SDK surface end-to-end (recordings, transforms, batch, dataset, pipeline,
comparator) on real weights.

| Script                                                       | Model                                 | Input                       | Expected output              |
| ------------------------------------------------------------ | ------------------------------------- | --------------------------- | ---------------------------- |
| `single/braindecode/bbl.py`                                  | MEG, 306-ch Elekta / 0.5 s            | synthetic MEG `.fif`        | `(windows, 512, 4)`          |
| `single/braindecode/bendr.py`                                | EEG, 20 ch / 4 s windows              | synthetic EEG `.fif`        | `(windows, 512)`             |
| `single/braindecode/biot/biot-prest.py`                      | EEG, 16 ch / 5 s windows              | synthetic EEG `.fif`        | `(windows, 256)`             |
| `single/braindecode/biot/biot-shhs.py`                       | EEG, 18 ch / 5 s windows              | synthetic EEG `.fif`        | `(windows, 256)`             |
| `single/braindecode/biot/biot-six-datasets.py`               | EEG, 18 ch / 5 s windows              | synthetic EEG `.fif`        | `(windows, 256)`             |
| `single/braindecode/brainbert.py`                            | iEEG, any channels                    | synthetic sEEG `.fif`       | `(windows, 768)`             |
| `single/brainlm.py`                                          | fMRI, A424 parcels                    | synthetic `(424, T)` `.npy` | `(windows, 768)`             |
| `single/brainof/brainof.py`                                  | Brain-OF, any channel count (47.5M)   | synthetic EEG `.fif`        | `(windows, 256)`             |
| `single/braindecode/brainomni/brainomni-base.py`             | EEG, montage-adaptive                 | synthetic EEG `.fif`        | `(windows, 8192)`            |
| `single/braindecode/brainomni/brainomni-tiny.py`             | EEG, montage-adaptive (tiny variant)  | synthetic EEG `.fif`        | `(windows, 4096)`            |
| `single/braindecode/braintokenizer.py`                       | EEG, 19-ch montage / 2 s              | synthetic EEG `.fif`        | `(windows, 16, 8, 256)`      |
| `single/braindecode/brant.py`                                | iEEG, 16 ch / 90 s windows            | synthetic sEEG `.fif`       | `(windows, 2048)`            |
| `single/braindecode/cbramod.py`                              | EEG, 19 ch / 30 s windows             | synthetic EEG `.fif`        | `(windows, 200)`             |
| `single/braindecode/codebrain.py`                            | EEG, 19 ch / 30 s windows             | synthetic EEG `.fif`        | `(windows, 200)`             |
| `single/braindecode/corteg/corteg-small.py`                  | iEEG, 8 ch + locs / 1 s               | synthetic iEEG `.fif`       | `(windows, 64, 512)`         |
| `single/braindecode/corteg/corteg-stanford-pooled.py`        | iEEG, 8 ch + locs / 1 s               | synthetic iEEG `.fif`       | `(windows, 64, 512)`         |
| `single/braindecode/diver1/diver-01s-tiny.py`                | iEEG, any montage + locs / 1 s        | synthetic iEEG `.fif`       | `(windows, 256)`             |
| `single/braindecode/diver1/diver-1s-small.py`                | iEEG, any montage + locs / 2 s        | synthetic iEEG `.fif`       | `(windows, 512)`             |
| `single/braindecode/duin.py`                                 | iEEG, 10 ch / 3 s windows             | synthetic iEEG `.fif`       | `(windows, 4800)`            |
| `single/braindecode/eegdino/eegdino-medium.py`               | EEG, 19 ch / 5 s windows              | synthetic EEG `.fif`        | `(windows, 512)`             |
| `single/braindecode/eegdino/eegdino-small.py`                | EEG, 19 ch / 5 s windows              | synthetic EEG `.fif`        | `(windows, 200)`             |
| `single/braindecode/eegpt.py`                                | EEG, 62-ch fixed montage              | synthetic EEG `.fif`        | `(windows, 2048)`            |
| `single/braindecode/epint.py`                                | EEG, any channels / 12 s windows      | synthetic EEG `.fif`        | `(windows, 512)`             |
| `single/braindecode/geonirs/geonirs-base.py`                 | fNIRS, 20 HbO/HbR pairs / 30 s        | synthetic fNIRS `.fif`      | `(windows, 30720)`           |
| `single/braindecode/geonirs/geonirs-large.py`                | fNIRS, 20 HbO/HbR pairs / 30 s        | synthetic fNIRS `.fif`      | `(windows, 61440)`           |
| `single/braindecode/jungmae.py`                              | fNIRS, 20 HbO/HbR pairs / 12 s        | synthetic `.npy` + sidecar  | `(windows, 23040)`           |
| `single/braindecode/labram.py`                               | EEG, canonical 10-10 names            | synthetic EEG `.fif`        | `(windows, 200)`             |
| `single/luna/luna.py`                                        | EEG, topology-agnostic                | synthetic EEG `.fif`        | `(1, patches, 256)`          |
| `single/braindecode/mapa.py`                                 | iEEG, 4 ch / 1 s windows              | synthetic iEEG `.fif`       | `(windows, 1536)`            |
| `single/braindecode/megxl.py`                                | MEG, 306-ch Neuromag / 150 s          | synthetic MEG `.fif`        | `(1, 156672)`                |
| `single/braindecode/mirepnet.py`                             | EEG, 45-ch motor montage / 4 s        | synthetic EEG `.fif`        | `(windows, 256)`             |
| `single/braindecode/mtrenirs.py`                             | fNIRS, 20 HbO/HbR pairs / 10 s        | synthetic fNIRS `.fif`      | `(windows, 5120)`            |
| `single/braindecode/mvpformer/mvpformer-m-pretrained.py`     | iEEG, 32 ch / 20 s windows            | synthetic iEEG `.fif`       | `(windows, 2048)`            |
| `single/braindecode/mvpformer/mvpformer-m-swec.py`           | iEEG, 32 ch / 20 s windows            | synthetic iEEG `.fif`       | `(windows, 2048)`            |
| `single/braindecode/mvpformer/mvpformer-s-fnusa.py`          | iEEG, 32 ch / 20 s windows            | synthetic iEEG `.fif`       | `(windows, 768)`             |
| `single/braindecode/mvpformer/mvpformer-s-mayo.py`           | iEEG, 32 ch / 20 s windows            | synthetic iEEG `.fif`       | `(windows, 768)`             |
| `single/braindecode/mvpformer/mvpformer-s-swec.py`           | iEEG, 32 ch / 20 s windows            | synthetic iEEG `.fif`       | `(windows, 768)`             |
| `single/braindecode/mvpformer/mvpformer-s.py`                | iEEG, 32 ch / 20 s windows            | synthetic iEEG `.fif`       | `(windows, 768)`             |
| `single/braindecode/neurorvq.py`                             | EEG, 19 ch / 4 s windows              | synthetic EEG `.fif`        | `(windows, 60800)`           |
| `single/braindecode/pratibha2.py`                            | EEG, 19-ch montage / 5 s              | synthetic EEG `.fif`        | `(windows, 512)`             |
| `single/reve.py`                                             | EEG, electrode positions              | synthetic EEG `.fif`        | `(1, ch, patches, 512)`      |
| `single/braindecode/samba/samba-100s.py`                     | EEG, 94-ch montage / 100 s            | synthetic EEG `.fif`        | `(1, 256)`                   |
| `single/braindecode/samba/samba-2s.py`                       | EEG, 94-ch montage / 2 s              | synthetic EEG `.fif`        | `(windows, 256)`             |
| `single/braindecode/signaljepa/signal-jepa-without-chans.py` | EEG, 19-ch montage / 2 s              | synthetic EEG `.fif`        | `(windows, 19, 64)`          |
| `single/braindecode/signaljepa/signal-jepa.py`               | EEG, 62-ch pretrain montage / 2 s     | synthetic EEG `.fif`        | `(windows, 62, 64)`          |
| `single/braindecode/signaljepa/signaljepa-contextual.py`     | EEG, 19-ch montage / 2 s              | synthetic EEG `.fif`        | `(windows, 19, 64)`          |
| `single/braindecode/signaljepa/signaljepa-postlocal.py`      | EEG, any channels / 2 s               | synthetic EEG `.fif`        | `(windows, 19, 64)`          |
| `single/braindecode/signaljepa/signaljepa-prelocal.py`       | EEG, 19-ch montage / 2 s              | synthetic EEG `.fif`        | `(windows, 64)`              |
| `single/braindecode/signaljepa/signaljepa-pretrained.py`     | EEG, 19-ch montage / 2 s              | synthetic EEG `.fif`        | `(windows, 64)`              |
| `single/braindecode/sleepfm.py`                              | EEG, 4 ch / 30 s windows              | synthetic EEG `.fif`        | `(windows, 128)`             |
| `single/braindecode/sleepfmstager.py`                        | EEG staging head, 4 ch / 30 s         | synthetic EEG `.fif`        | `(windows, 128)`             |
| `single/braindecode/steegformer/steegformer-base.py`         | EEG, 22 ch / ~7.8 s windows           | synthetic EEG `.fif`        | `(windows, 768)`             |
| `single/braindecode/steegformer/steegformer-large.py`        | EEG, 22 ch / ~7.8 s windows           | synthetic EEG `.fif`        | `(windows, 1024)`            |
| `single/braindecode/steegformer/steegformer-largev2.py`      | EEG, 22 ch / ~7.8 s windows           | synthetic EEG `.fif`        | `(windows, 1024)`            |
| `single/braindecode/steegformer/steegformer-small.py`        | EEG, 22 ch / ~7.8 s windows           | synthetic EEG `.fif`        | `(windows, 512)`             |
| `single/facebook/universal-brain-base.py`                    | EEG/MEG/iEEG/fMRI/fNIRS encoder (85M) | synthetic EEG `.fif`        | `(windows, ch×patches, 768)` |
| `single/facebook/universal-brain-small.py`                   | EEG, any channels / 8 s               | synthetic EEG `.fif`        | `(1, 544, 384)`              |
| `single/facebook/universal-brain-tiny.py`                    | EEG, any channels / 8 s               | synthetic EEG `.fif`        | `(1, 544, 192)`              |
| `single/facebook/universal-brain-xtiny.py`                   | EEG, any channels / 8 s               | synthetic EEG `.fif`        | `(1, 544, 128)`              |
| `single/braindecode/zuna.py`                                 | EEG, 19-ch montage / 1.5 s            | synthetic EEG `.fif`        | `(windows, 19, 32)`          |

Generated inputs land in `data/` (or `single/data/` for the per-model scripts)
(gitignored). Swap the path for a real recording — see
`../../packages/landing/docs/examples/` for each model's input contract
(`<family>/<model>.md`, or `<model>.md` at the root for single-model families).
