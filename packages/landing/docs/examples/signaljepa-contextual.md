# Signal-JEPA Contextual — EEG

Signal-JEPA Contextual downstream architecture (~3.5M params): SSL encoder + contextual transformer head on the same fixed 19-channel montage as `signaljepa-pretrained`.

Checkpoint: `braindecode/SignalJEPA-Contextual-pretrained`.

## Install

```bash
uv tool install 'obrian[hf,models,braindecode] @ https://github.com/hieudoanm/obrian/releases/download/latest/obrian.tar.gz'
obrian pull signaljepa-contextual
```

## Input requirements

- Modality `EEG`; fixed 19-channel montage, matched by name
- Resampled to 128 Hz automatically
- Window: **2 s**
- Scaling: 0.5-40 Hz band-pass + volts -> microvolts

## Run

```bash
obrian run signaljepa-contextual -i recording.fif -m EEG
```

## Expected output

Per-channel encoder features per window (verified on MPS):

```
shape:  [60, 19, 64]    # 120 s recording -> 60 windows
```

## Gotchas

- All 19 montage channels must be present (Fp1..Pz, matched case-insensitively).
- The classification head is randomly initialized upstream; features are the encoder output.
