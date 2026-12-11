# DIVER-1 1s Small — iEEG

DIVER-1 1s Small (~50.6M params, joint iEEG+EEG pretraining): any-variate attention with 1 s patches. Largest of the two released DIVER checkpoints.

Checkpoint: `braindecode/DIVER-1-1s-small`.

## Install

```bash
uv tool install 'obrian[hf,models,braindecode] @ https://github.com/hieudoanm/obrian/releases/download/latest/obrian.tar.gz'
obrian pull diver-1s-small
```

## Input requirements

- Modality `iEEG`; any channel count/montage
- Resampled to 500 Hz automatically
- Window: **2 s (1000 samples)**
- Scaling: per-channel p95 absolute (adapter-chosen; upstream publishes no recipe)
- Positions come from `loc[:3]` when present; missing locs degrade to zero position embeddings rather than failing.

## Run

```bash
obrian run diver-1s-small -i recording.fif -m iEEG
```

## Expected output

Mean-pooled encoder embedding per window (verified on MPS):

```
shape:  [60, 512]    # 120 s recording -> 60 windows
```

## Gotchas

- All channels are labelled SEEG/depth contacts — grid vs strip subtype is unavailable through OBrian's loc passthrough.
- `pooling="mean"` is used so any montage works.
- Upstream is joint iEEG/EEG; OBrian's adapter currently wires the iEEG path only.
