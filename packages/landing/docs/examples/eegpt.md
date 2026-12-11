# EEGPT — EEG

EEGPT (Wang et al., NeurIPS 2024) is a channel/patch-level masked autoencoding transformer for EEG. **256 Hz, fixed 62-channel montage (FP1..O2), 4 s windows**, ~25.3M params, BSD-3 weights.

The differentiator: a learned channel embedding gives every electrode a spatial identity, and the masked-autoencoding objective makes it robust to missing channels at fine-tuning time — but the released checkpoint still expects its full 62-channel pretraining montage.

Checkpoint: `braindecode/eegpt-pretrained`.

## Install

```bash
uv tool install 'obrian[hf,models,braindecode] @ https://github.com/hieudoanm/obrian/releases/download/latest/obrian.tar.gz'
obrian pull eegpt
```

## Input requirements

- Modality `eeg`; MNE file or array with **all 62 montage channel names** present (matched case-insensitively, reordered automatically; extra channels are dropped, missing ones raise an error)
- Resampled to 256 Hz automatically
- Minimum duration: **4 s** (1024 samples at 256 Hz)
- Scaling: per-channel p95 absolute

## Run

```bash
obrian run eegpt -i recording.fif -m eeg
```

## Expected output

One 2048-d embedding per 4 s window (verified on MPS):

```
shape:  [30, 2048]    # 120 s recording -> 30 windows
```

## Gotchas

- **This is the most demanding montage in the catalogue** — you need the full FP1..O2 62-channel set. Recordings on 19/32-channel caps will fail with a missing-channels error; use EEG-DINO or EpiNT instead.
- Channel names like `EEG 001` won't match — rename to standard labels.
