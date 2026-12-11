# BrainTokenizer — EEG

BrainTokenizer, the stage-1 VQ tokenizer of BrainOmni (~6.1M params): SEANet encoder + residual VQ + cross-attention to 16 neuro sources. **256 Hz, 2 s windows.**

Checkpoint: `braindecode/braintokenizer-pretrained`.

## Install

```bash
uv tool install 'obrian[hf,models,braindecode] @ https://github.com/hieudoanm/obrian/releases/download/latest/obrian.tar.gz'
obrian pull braintokenizer
```

## Input requirements

- Modality `eeg`; fixed 19-channel montage, matched by name
- Resampled to 256 Hz automatically
- Minimum duration: **2 s** (512 samples at 256 Hz)
- Scaling: virtual reference (per-timepoint channel mean) + group std (BrainOmni recipe)

## Run

```bash
obrian run braintokenizer -i recording.fif -m eeg
```

## Expected output

Quantized latent tokens per window — not a pooled embedding (verified on MPS):

```
shape:  [60, 16, 8, 256]    # 120 s recording -> 60 windows x 16 neuro x 8 tokens x 256 emb
```

## Gotchas

- Output is `(batch, n_neuro, n_tokens, emb_dim)` VQ latents, meant as input to BrainOmni-style decoders.
- Geometry conditions cross-attention but weights do not depend on positions.
