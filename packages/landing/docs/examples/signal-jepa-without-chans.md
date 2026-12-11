# Signal-JEPA (channel-agnostic) — EEG

Signal-JEPA without-chans variant (~3.5M params): the channel embedding is re-initialized from channel locations on a fixed 19-channel colin27_1020 montage. **128 Hz, 2 s windows.**

Checkpoint: `braindecode/signal-jepa_without-chans`.

## Install

```bash
uv tool install 'obrian[hf,models,braindecode] @ https://github.com/hieudoanm/obrian/releases/download/latest/obrian.tar.gz'
obrian pull signal-jepa-without-chans
```

## Input requirements

- Modality `eeg`; fixed 19-channel montage (Fp1..O2), matched by name
- Resampled to 128 Hz automatically; 0.5-40 Hz band-pass
- Minimum duration: **2 s** (256 samples at 128 Hz)
- Scaling: volts -> microvolts

## Run

```bash
obrian run signal-jepa-without-chans -i recording.fif -m eeg
```

## Expected output

Per-token contextual features per window (verified on MPS):

```
shape:  [60, 19, 64]    # 120 s recording -> 60 windows x 19 ch x 64 tokens
```

## Gotchas

- The channel embedding is randomly initialized (no pretrained table) — features differ from the aligned variant.
- Output is per-channel tokens, not a pooled vector.
