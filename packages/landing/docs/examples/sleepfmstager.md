# SleepFM Stager — EEG

SleepFMStager pairs the SleepFM encoder with a trained 5-class sleep-staging head — it returns **class logits**, not generic features. **128 Hz, 30 s windows** (one epoch per window), 4 EEG channels; CC BY-NC weights (non-commercial).

The released stager encodes BAS, RESP, EKG and EMG channels separately — pass `channel_modalities` to reproduce that split; the EEG-only path used here treats all picked channels as EEG.

Checkpoint: `braindecode/SleepFMStager`.

## Install

```bash
uv tool install 'obrian[hf,models,braindecode] @ https://github.com/hieudoanm/obrian/releases/download/latest/obrian.tar.gz'
obrian pull sleepfmstager
```

## Input requirements

- Modality `eeg`; any 4 channels (fixed count)
- Resampled to 128 Hz automatically
- Minimum duration: **30 s** (3840 samples at 128 Hz)
- Scaling: per-channel p95 absolute

## Run

```bash
obrian run sleepfmstager -i recording.fif -m eeg
```

## Expected output

One embedding per window (verified on MPS):

```
shape:  [4, 128]    # 120 s recording -> 4 epoch windows
```

## Gotchas

- Output is staging logits (5 sleep stages), not embeddings — downstream consumers should argmax/softmax accordingly.
- Weights are CC BY-NC — non-commercial use only.
