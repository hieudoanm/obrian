# SAMBA-100 — EEG

SAMBA-100, the authors' retrained encoder (~0.4M params; Mamba-2 + cross-domain squeeze-excitation). **128 Hz, 100 s windows.**

Checkpoint: `braindecode/samba-100-pretrained`.

## Install

```bash
uv tool install 'obrian[hf,models,braindecode] @ https://github.com/hieudoanm/obrian/releases/download/latest/obrian.tar.gz'
obrian pull samba-100s
```

## Input requirements

- Modality `eeg`; fixed 94-channel montage, matched by name
- Resampled to 128 Hz automatically
- Minimum duration: **100 s** (12800 samples at 128 Hz)
- Scaling: per-channel p95 of each window (documented)

## Run

```bash
obrian run samba-100s -i recording.fif -m eeg
```

## Expected output

One embedding per window (verified on MPS):

```
shape:  [1, 256]    # 120 s recording -> 1 window
```

## Gotchas

- Needs >= 100 s of clean EEG per window — short recordings yield zero windows.
- Pretrained on TUAB.
