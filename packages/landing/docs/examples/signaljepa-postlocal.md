# Signal-JEPA PostLocal — EEG

Signal-JEPA PostLocal downstream architecture (~14k params): feature encoder only — no channel embedding, no transformer — so any channel count works.

Checkpoint: `braindecode/SignalJEPA-PostLocal-pretrained`.

## Install

```bash
uv tool install 'obrian[hf,models,braindecode] @ https://github.com/hieudoanm/obrian/releases/download/latest/obrian.tar.gz'
obrian pull signaljepa-postlocal
```

## Input requirements

- Modality `EEG`; any channel count
- Resampled to 128 Hz automatically
- Window: **2 s**
- Scaling: 0.5-40 Hz band-pass + volts -> microvolts

## Run

```bash
obrian run signaljepa-postlocal -i recording.fif -m EEG
```

## Expected output

Per-channel encoder features per window (verified on MPS):

```
shape:  [60, 19, 64]    # 120 s recording -> 60 windows (19-ch input)
```

## Gotchas

- Very small encoder (feature extractor only); expect limited representational power vs the full Signal-JEPA.
- The classification head is randomly initialized upstream; features are the encoder output.
