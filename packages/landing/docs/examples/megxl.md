# MEGXL — MEG

MEG-XL is a MEG foundation model built on a BioCodec neural tokenizer (~24M params). **50 Hz, fixed 306-channel Neuromag montage** matched by name (`MEG 0113` … `MEG 2641`), **150 s windows**.

Upstream preprocessing is 0.1-40 Hz band-pass applied _before_ downsampling to 50 Hz, plus baseline correction and robust scaling per 3 s epoch. The adapter reproduces the band-pass as 0.1-20 Hz post-resample (the 40 Hz edge cannot exist above the 25 Hz Nyquist) and does **not** reproduce baseline correction or per-epoch scaling — a recorded deviation. The tokenizer RMS-normalizes each channel internally.

Checkpoint: `braindecode/megxl-pretrained`.

## Install

```bash
uv tool install 'obrian[hf,models,braindecode] @ https://github.com/hieudoanm/obrian/releases/download/latest/obrian.tar.gz'
obrian pull megxl
```

## Input requirements

- Modality `meg`; all 306 Neuromag sensor names matched by name and reordered to the checkpoint montage — a full VectorView/Neuromag-306 recording is required
- Resampled to 50 Hz automatically
- Minimum duration: **150 s** (7500 samples at 50 Hz)
- Scaling: none (tokenizer-internal RMS normalization)

## Run

```bash
obrian run megxl -i recording.fif -m meg
```

## Expected output

One embedding per window (verified on MPS):

```
shape:  [1, 156672]  # 200 s recording -> 1 window of 150 s
```

## Gotchas

- Requires the full 306-channel Neuromag montage — partial sensor sets are rejected.
- Baseline correction and per-epoch robust scaling from the authors' pipeline are not reproduced; embeddings may differ from published results on identically-named inputs.
