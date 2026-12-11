# BrainOmni Base — EEG

BrainOmni (Xiao et al., NeurIPS 2025, arXiv:2505.18185) combines a frozen BrainTokenizer with criss-cross attention for EEG. **256 Hz, 2 s windows, variable channel count with real montage adaptation**, MIT weights.

Unlike the positional-channel models, BrainOmni uses actual sensor positions — it calls `adapt_input` with the recording's `info["chs"]`.

Checkpoint: `braindecode/brainomni-base-pretrained`.

## Install

```bash
uv tool install 'obrian[hf,models,braindecode] @ https://github.com/hieudoanm/obrian/releases/download/latest/obrian.tar.gz'
obrian pull brainomni-base
```

## Input requirements

- Modality `eeg`; **MNE file required** — sensor positions come from the file header, so `.npy` input is rejected
- Any channel count and any names — `-c` optional
- Resampled to 256 Hz automatically (declared to the model's adapter)
- Minimum duration: **2 s** per window (512 samples)
- Scaling: per-channel p95 absolute
- The montage adaptation is cached per unique (channels, sfreq) combo

## Run

```bash
obrian run brainomni-base -i resting.fif -m eeg
# or pick a subset:
obrian run brainomni-base -i resting.fif -m eeg -c Fp1,Fp2,Fz,F3,Fz,F4,C3,Cz,C4,P3,Pz,P4
```

## Expected output

Per-window token matrix — note the large feature dim:

```
encoded brainomni-base with eeg
  device: mps
  shape:  [30, 8192]    # verified: many windows x 8192 features
  dtype:  float32
```

## Gotchas

- **Requires correct sensor positions in the file.** If your `.fif`/`.edf` lacks a montage (positions all zero), `adapt_input` can't map channels — set a standard montage in MNE before exporting.
- Output is wide (8192-d per window) — downstream classifiers will want pooling or PCA.
- First encode per montage pays a one-time `adapt_input` cost.
