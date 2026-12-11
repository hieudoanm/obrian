# EEG-DINO Small — EEG

EEG-DINO Small (Wang et al., MICCAI 2025) is a DINOv2-style hierarchical self-distilled encoder pretrained on >9,000 h of TUEG (19 common 10-20 channels, CBraMod preprocessing). **200 Hz, fixed 19-channel montage (Fp1..O2), 5 s windows**, ~4.5M params, BSD-3 weights.

Checkpoint: `braindecode/eegdino-small-pretrained` (student encoder — the released DINO checkpoint's teacher half is not hosted).

## Install

```bash
uv tool install 'obrian[hf,models,braindecode] @ https://github.com/hieudoanm/obrian/releases/download/latest/obrian.tar.gz'
obrian pull eegdino-small
```

## Input requirements

- Modality `eeg`; all 19 montage channels present (matched by name, reordered automatically; extra channels dropped)
- Resampled to 200 Hz automatically
- Minimum duration: **5 s** (1000 samples at 200 Hz)
- Scaling: **microvolts / 100** — the released weights' documented input scale; the model does not rescale internally

## Run

```bash
obrian run eegdino-small -i recording.fif -m eeg
```

## Expected output

One 200-d embedding per 5 s window (verified on MPS):

```
shape:  [24, 200]    # 120 s recording -> 24 windows
```

## Gotchas

- Sampling rate matters — the authors warn that off-200 Hz input degrades embeddings; the adapter resamples but expect some quality loss.
- For the larger variant use `eegdino-medium` (same montage, 512-d out).
