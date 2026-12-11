# Universal Brain XTiny — EEG

Smallest released Universal Brain encoder (~46M params). Same upstream processor/encoder pipeline as `universal-brain-base` (base); this package pins the XTiny checkpoint. Needs >35 s for the upstream 0.1 Hz high-pass — 120 s is plenty.

Checkpoint: `facebook/universal-brain-xtiny`.

## Install

```bash
uv tool install 'obrian[hf,models,universal-brain-base] @ https://github.com/hieudoanm/obrian/releases/download/latest/obrian.tar.gz'
obrian pull universal-brain-xtiny
```

## Input requirements

- Modality `EEG`; any EEG channels
- Resampled to delegated to upstream processor Hz automatically
- Window: **8 s (electrophysiology)**
- Scaling: upstream processor (model-defined)

## Run

```bash
obrian run universal-brain-xtiny -i recording.fif -m EEG
```

## Expected output

Token grid from the upstream encoder (verified on MPS):

```
shape:  [1, 544, 128]    # 120 s recording -> one 8 s segment
```

## Gotchas

- Requires the `universal-brain-base` extra (Meta `neuroai` packages, Python >= 3.12).
- Weights are CC BY-NC 4.0 (non-commercial).
- Only the EEG path is inference-verified; MEG/iEEG/fNIRS/fMRI share the adapter but are untested.
