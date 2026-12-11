# MIRepNet — EEG

MIRepNet (Liu et al.) is a motor-imagery EEG foundation model: CNN+Transformer pretrained for motor-imagery decoding. **250 Hz, fixed 45-channel motor-area montage, 4 s windows**, ~5.1M params, MIT weights.

The differentiator: a fixed dense montage over sensorimotor cortex (F7..P8). Channels are matched **by name** (case-insensitive) and reordered to the checkpoint's order; missing channels are rejected.

Checkpoint: `braindecode/mirepnet-pretrained`.

## Install

```bash
uv tool install 'obrian[hf,models,braindecode] @ https://github.com/hieudoanm/obrian/releases/download/latest/obrian.tar.gz'
obrian pull mirepnet
```

## Input requirements

- Modality `eeg`; the 45-channel montage must be present (extras are dropped): `F7 F5 F3 F1 FZ F2 F4 F6 F8 FT7 FC5 FC3 FC1 FCZ FC2 FC4 FC6 FT8 T7 C5 C3 C1 CZ C2 C4 C6 T8 TP7 CP5 CP3 CP1 CPZ CP2 CP4 CP6 TP8 P7 P5 P3 P1 PZ P2 P4 P6 P8`
- Resampled to 250 Hz automatically
- **8–30 Hz band-pass applied** by the adapter (the paper's documented filter; the released checkpoint does not apply it)
- Minimum duration: **4 s** (1000 samples at 250 Hz)
- Scale: per-channel p95 absolute (adapter-chosen; the upstream norm is not documented — see provenance)

## Run

```bash
obrian run mirepnet -i recording.fif -m eeg
```

## Expected output

One 256-d embedding per 4 s window (verified on MPS):

```
shape:  [30, 256]    # 120 s recording -> 30 windows
```

## Gotchas

- Per-subject **Euclidean alignment** (a multi-trial covariance step in the paper) is **not** applied — it requires several trials of the same subject and cannot be done per-window. Recorded as a deviation in provenance.
- The band-pass is the only filter applied; line noise and drift are left to the user if the downstream task needs them removed.
