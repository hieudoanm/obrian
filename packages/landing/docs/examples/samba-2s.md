# SAMBA-2 — EEG

SAMBA-2, the authors' retrained encoder (~0.4M params; Mamba-2 + cross-domain squeeze-excitation). **128 Hz, 2 s windows.**

Checkpoint: `braindecode/samba-2-pretrained`.

## Install

```bash
uv tool install 'obrian[hf,models,braindecode] @ https://github.com/hieudoanm/obrian/releases/download/latest/obrian.tar.gz'
obrian pull samba-2s
```

## Input requirements

- Modality `eeg`; fixed 94-channel montage, matched by name
- Resampled to 128 Hz automatically
- Minimum duration: **2 s** (256 samples at 128 Hz)
- Scaling: per-channel p95 of each window (documented)

## Run

```bash
obrian run samba-2s -i recording.fif -m eeg
```

## Expected output

One embedding per window (verified on MPS):

```
shape:  [60, 256]    # 120 s recording -> 60 windows
```

## Gotchas

- 94-channel montage is dense (includes AF/FT/TP/PO rows plus M1/M2/A1/A2).
- Pretrained on Emotiv/HBN/Muse/DICE — not TUAB.
