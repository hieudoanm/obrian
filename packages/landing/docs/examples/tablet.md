# TABLeT — fMRI

TABLeT (CVPR 2026): a voxel-level fMRI foundation model (129.5M params, Apache-2.0). Volumes are tokenised slice-wise along all three anatomical axes by a frozen DC-AE image autoencoder, then encoded by a 12-layer/896-d transformer with RoPE and grouped-query attention. Output is the 896-d CLS token — the representation feeding every downstream head in the paper. The vendored transformer is near-verbatim upstream with strict checkpoint loading.

Weights: https://huggingface.co/beotborry/TABLeT_pretrained — fetched by `obrian pull tablet` (two artifacts: the MAE encoder checkpoint and the DC-AE tokenizer).

## Install

```bash
uv tool install 'obrian[hf,models,tablet]'
obrian pull tablet
```

## Input requirements

- 4-D voxel volume `(T, X, Y, Z)` — `.nii/.nii.gz` via the `[nifti]` extra or `.npy`/`from_array`.
- Spatial dims ≤ 96³ (symmetrically zero-padded); frames are clamped and global-max scaled to [-1, 1] adapter-side.
- Pretrained at 256 frames/clip; RoPE is length-flexible so shorter recordings encode — documented as off-distribution.
- Runnable example: `examples/models/single/tablet.py` (uses T=2 to keep runtime tractable).

## Run

```bash
obrian run tablet -i bold.nii.gz -m fmri
```

## Expected output

One 896-d CLS embedding per clip. **Cost warning:** inference is dominated by 3 × 96 DC-AE slice encodings _per frame_ — this is the most expensive-per-inference model in the registry by far. Encode short clips first.

## Gotchas

- `inference_verified` is pending CI proof — the strict weight load (129.5M params, zero missing/unexpected keys) and contract validation are verified, end-to-end hardware verification is in progress.
- Volumes larger than 96³ are rejected — resample or crop upstream; the adapter never silently resizes anatomy.
