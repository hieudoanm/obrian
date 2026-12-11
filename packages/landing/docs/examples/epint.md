# EpiNT — EEG

EpiNT (Zhang et al., 2025) is a cross-modal epileptic-signal harmonization transformer pretrained to map scalp EEG and iEEG into a shared space. **256 Hz, channel-independent, 12 s windows**, ~19.2M params, MIT weights.

The differentiator: each channel is encoded **alone** and class tokens are averaged — no fixed montage, no channel identity. Any channel count works.

Checkpoint: `braindecode/epint-pretrained`.

## Install

```bash
uv tool install 'obrian[hf,models,braindecode] @ https://github.com/hieudoanm/obrian/releases/download/latest/obrian.tar.gz'
obrian pull epint
```

## Input requirements

- Modality `eeg`; **any channel count and any names** — no montage requirement at all
- Resampled to 256 Hz automatically
- Minimum duration: **12 s** (3072 samples at 256 Hz)
- Scaling: volts → microvolts (authors' documented preparation; the model applies instance norm internally)

## Run

```bash
obrian run epint -i recording.fif -m eeg
```

## Expected output

One 512-d embedding per 12 s window (verified on MPS):

```
shape:  [10, 512]    # 120 s recording -> 10 windows
```

## Gotchas

- Channel independence means montage information is discarded — good for heterogeneous datasets, weaker for tasks where spatial layout matters.
- The checkpoint was trained for cross-modal harmonization; embeddings are most meaningful when comparing across recording types.
