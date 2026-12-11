# CBraMod — EEG

CBraMod learns criss-cross spatiotemporal EEG representations (CRVR lab, NeurIPS 2024). **19 channels, 200 Hz, 30 s windows**, ~4.9M params, MIT weights. Best for longer resting-state or task recordings.

Checkpoint: `braindecode/cbramod-pretrained`.

## Install

```bash
uv tool install 'obrian[hf,models,braindecode] @ https://github.com/hieudoanm/obrian/releases/download/latest/obrian.tar.gz'
obrian pull cbramod
```

## Input requirements

- Modality `eeg`; MNE file or `.npy`
- Exactly **19 channels** — the checkpoint's montage is positional
- Resampled to 200 Hz automatically
- Minimum duration: **30 s** per window (6000 samples) — this is the longest window of the EEG family
- Scaling: microvolts / 100 (OpenEEGBench eval norm)

## Run

```bash
obrian run cbramod -i resting_state.fif -m eeg \
  -c Fp1,Fp2,Fpz,F3,Fz,F4,F7,F8,C3,Cz,C4,P3,Pz,P4,O1,Oz,O2,T7,T8
```

## Expected output

One 200-d embedding per 30 s window:

```
encoded cbramod with eeg
  device: cpu
  shape:  [2, 200]     # 60 s recording -> 2 windows
  dtype:  float32
```

## Gotchas

- **Needs ≥30 s of clean data.** A typical 10-minute resting recording gives ~20 windows — fine. Epoched event files often won't reach one full window; concatenate or pick a longer file.
- Only complete windows are encoded — the remainder is dropped and the count is in provenance.
- If your montage isn't the expected 19, `-c` must still select exactly 19 names; the model treats them positionally.
