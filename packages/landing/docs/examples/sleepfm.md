# SleepFM — EEG

SleepFM (Thapa et al. 2026, _Nature Medicine_) is a multimodal polysomnography foundation model pretrained with leave-one-out contrastive learning on >585,000 h of PSG. This adapter exposes the **EEG path** of the braindecode port. **128 Hz, 30 s windows, 4 channels**, ~4.8M params, CC BY-NC 4.0 weights.

Important: the released encoder is **contrastive and carries no classification head** — `final_layer` is randomly initialised, so outputs are encoder features for downstream fine-tuning or linear probing, not sleep-stage predictions.

Checkpoint: `braindecode/SleepFM`.

## Install

```bash
uv tool install 'obrian[hf,models,braindecode] @ https://github.com/hieudoanm/obrian/releases/download/latest/obrian.tar.gz'
obrian pull sleepfm
```

## Input requirements

- Modality `eeg`; **exactly 4 channels** (any names — pass `channels=[...]` to select)
- Resampled to 128 Hz automatically
- Minimum duration: **30 s** (3840 samples at 128 Hz)
- Scale: per-channel p95 absolute (adapter-chosen; the upstream preprocessing recipe is not published as a fixed spec)

## Run

```bash
obrian run sleepfm -i recording.fif -m eeg --channels Fp1,Fp2,O1,O2
```

## Expected output

One 128-d trial-level embedding per 30 s window (verified on MPS):

```
shape:  [4, 128]     # 120 s recording -> 4 windows
```

## Gotchas

- Non-commercial weights (CC BY-NC 4.0).
- For actual sleep staging, the companion `SleepFMStager` checkpoint adds the trained head — not yet wrapped as a separate OBrian model.
- The upstream model is multimodal PSG; EEG-only inputs exercise only one modality of the pretrained space.
