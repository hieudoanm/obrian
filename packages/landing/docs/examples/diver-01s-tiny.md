# DIVER-1 0.1s Tiny — iEEG

DIVER-1 0.1s Tiny (~12.7M params, iEEG-pretrained): any-variate attention over a (channel, time-patch) grid with 0.1 s patches.

Checkpoint: `braindecode/DIVER-1-0.1s-tiny`.

## Install

```bash
uv tool install 'obrian[hf,models,braindecode] @ https://github.com/hieudoanm/obrian/releases/download/latest/obrian.tar.gz'
obrian pull diver-01s-tiny
```

## Input requirements

- Modality `iEEG`; any channel count/montage
- Resampled to 500 Hz automatically
- Window: **1 s (500 samples)**
- Scaling: per-channel p95 absolute (adapter-chosen; upstream publishes no recipe)
- Positions come from `loc[:3]` when present; missing locs degrade to zero position embeddings rather than failing.

## Run

```bash
obrian run diver-01s-tiny -i recording.fif -m iEEG
```

## Expected output

Mean-pooled encoder embedding per window (verified on MPS):

```
shape:  [120, 256]    # 120 s recording -> 120 windows
```

## Gotchas

- All channels are labelled SEEG/depth contacts — grid vs strip subtype is unavailable through OBrian's loc passthrough.
- `pooling="mean"` is used so any montage works (the flatten head is tied to the saved 6-ch geometry).
