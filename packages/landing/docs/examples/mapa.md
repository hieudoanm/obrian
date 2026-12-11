# MAPA — iEEG

MAPA is an iEEG foundation model pretrained on the Brain Treebank (~21M params) with a spectrogram frontend that z-scores internally. **2048 Hz, 1 s windows**, 4 channels; channel names are read as clinical contact labels.

Checkpoint: `braindecode/mapa-pretrained`.

## Install

```bash
uv tool install 'obrian[hf,models,braindecode] @ https://github.com/hieudoanm/obrian/releases/download/latest/obrian.tar.gz'
obrian pull mapa
```

## Input requirements

- Modality `ieeg`; any 4 channels (fixed count)
- Resampled to 2048 Hz automatically — expect large arrays; recordings are upsampled heavily from typical iEEG rates
- Minimum duration: **1 s** (2048 samples at 2048 Hz)
- Scaling: none — frontend z-scores internally

## Run

```bash
obrian run mapa -i recording.fif -m ieeg
```

## Expected output

One embedding per window (verified on MPS):

```
shape:  [120, 1536]  # 120 s recording -> 120 windows
```

## Gotchas

- 2048 Hz upsampling from ~1000 Hz iEEG is interpolation, not new information — embeddings reflect the frontend's view, not added detail.
- Clinical contact labels (e.g. `LA01`-style names) are read for region metadata where present.
