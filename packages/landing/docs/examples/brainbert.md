# BrainBERT — iEEG

BrainBERT (Wang et al.) is a self-supervised transformer for intracranial EEG — sEEG and ECoG. **2048 Hz, 1 s windows, any channel count**, MIT weights. The model computes its own STFT internally, so input stays in raw volts with no extra scaling.

Checkpoint: `braindecode/brainbert-pretrained`.

## Install

```bash
uv tool install 'obrian[hf,models,braindecode] @ https://github.com/hieudoanm/obrian/releases/download/latest/obrian.tar.gz'
obrian pull brainbert
```

## Input requirements

- Modality `ieeg` (auto-detected from sEEG/ECoG/DBS channel types, or pass `-m ieeg`)
- MNE file (`.fif`, `.edf`, …) — iEEG files usually come as `.edf` or BrainVision
- **Any channel count** — each channel becomes independent spectrogram tokens
- Resampled to 2048 Hz automatically (high — expect slower encodes)
- Minimum duration: **1 s** per window (2048 samples)
- Scaling: none — STFT z-score is inside the model

## Run

```bash
obrian run brainbert -i seizure.edf -m ieeg
# channel subset works too:
obrian run brainbert -i seizure.edf -m ieeg -c AD1,AD2,AH1,AH2
```

## Expected output

One 768-d embedding per 1 s window **per channel group** — the verified shape on a multi-minute recording was `(120, 768)`:

```
encoded brainbert with ieeg
  device: cpu
  shape:  [120, 768]
  dtype:  float32
```

## Gotchas

- 2048 Hz resampling roughly doubles typical iEEG rates — a 5-minute recording produces ~300 windows; budget CPU time accordingly.
- iEEG channel names are patient-specific (`AD1`, `AH2`, …) — there's no canonical montage, which is why the model accepts any count.
- Works on both sEEG (depth) and ECoG (grid) — the pick kind covers both.
