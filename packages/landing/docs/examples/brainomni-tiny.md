# BrainOmni Tiny — EEG

BrainOmni Tiny is the compact variant of BrainOmni (Xiao et al. 2025, NeurIPS): a frozen BrainTokenizer + criss-cross attention EEG foundation model. **256 Hz, 2 s windows**, ~15.4M params, MIT weights.

Same pipeline as `brainomni-base`: the montage is adapted onto the canonical EEG layout from sensor positions, so the input must be an MNE-readable file (`.fif`, `.edf`, `.vhdr`, `.snirf`, …) with channel locations.

Checkpoint: `braindecode/brainomni-tiny-pretrained`.

## Install

```bash
uv tool install 'obrian[hf,models,braindecode] @ https://github.com/hieudoanm/obrian/releases/download/latest/obrian.tar.gz'
obrian pull brainomni-tiny
```

## Input requirements

- Modality `eeg`; **any channel count** — but the file must carry sensor positions (in-memory arrays are not supported)
- Resampled to 256 Hz automatically
- Minimum duration: **2 s** (512 samples at 256 Hz)
- Scale: per-channel p95 absolute

## Run

```bash
obrian run brainomni-tiny -i recording.fif -m eeg
```

## Expected output

One 4096-d embedding per 2 s window (verified on MPS):

```
shape:  [60, 4096]   # 120 s recording -> 60 windows
```

## Gotchas

- Same montage-adaptation caveats as `brainomni-base`: unusual or missing electrode positions degrade the canonical-layout mapping.
- Tiny ≠ distilled: it is a smaller independently pretrained checkpoint, not a compressed version of the base model.
