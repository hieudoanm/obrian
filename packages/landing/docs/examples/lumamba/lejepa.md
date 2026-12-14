# LuMamba LeJEPA — EEG

LuMamba (PulpBio): a query-unified Mamba encoder (4.09M params) self-supervised with LeJEPA on EEG at 256 Hz — a pure-PyTorch port in obrian replaces the upstream CUDA-only mamba-ssm dependency, so it runs on CPU and Apple Silicon. Two checkpoint variants differ only in pretraining slice length. Weights are CC BY-ND — usable unmodified for inference.

Weights: https://huggingface.co/PulpBio/LuMamba — fetched by `obrian pull lumamba-lejepa-128` / `obrian pull lumamba-lejepa-300`.

## Install

```bash
uv tool install 'obrian[hf,models,lumamba]'
obrian pull lumamba-lejepa-128   # or lumamba-lejepa-300
```

## Input requirements

- EEG at **256 Hz** with electrode positions derivable from channel names (standard 10-20/10-10 montages) — the LEAD positional embedding needs them.
- Montage-agnostic: any channel set the position tables cover.
- Runnable examples: `examples/models/single/lumamba-lejepa-128.py`, `examples/models/single/lumamba-lejepa-300.py`.

## Run

```bash
obrian run lumamba-lejepa-128 -i recording.fif -m eeg
```

## Expected output

384-d embeddings, mean-pooled over windows; length-flexible fallback for recordings shorter than the slice length.

## Gotchas

- The 128/300 variants differ in pretraining slice length — pick the one matching your typical epoch duration; both share the same architecture.
- Non-standard montages fall back to montage-free positional encoding with a provenance note.
