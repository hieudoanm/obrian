# LUNA — EEG

LUNA (Döner et al., NeurIPS 2025, arXiv:2510.22257) is a topology-agnostic EEG model: **learned queries cross-attend channel-wise patch features into a fixed-size latent**, so compute and memory scale linearly with channel count instead of quadratically. Pretrained on

> 21,000 hours of TUEG + Siena. **Base checkpoint ~7M params**, weights CC BY-ND 4.0.

Like REVE this is position-aware — electrode coordinates come from the MNE header — but LUNA's channel-unification means dense 60-ch caps cost about the same as 4-ch recordings.

Checkpoint: `PulpBio/LUNA` → `LUNA_base.safetensors` (~27 MB; Large 43M and Huge 311M exist upstream but aren't packaged).

## Install

```bash
uv tool install 'obrian[hf,models,braindecode] @ https://github.com/hieudoanm/obrian/releases/download/latest/obrian.tar.gz'
obrian pull luna
```

## Input requirements

- Modality `eeg`; **MNE file required** — positions come from the header
- **Any channel count, any names** — queries unify whatever arrives
- Resampled to **256 Hz** (TUEG pretraining rate); patch size 40 samples
- Per-channel **z-score** (documented eval norm)
- Processed in 60 s chunks; features concatenate along the patch axis

## Run

```bash
obrian run luna -i recording.fif -m eeg
obrian run luna -i high_density.fif -m eeg -c Fp1,AF3,F5,F7,FT9,FC5,FC1,FC2,FC6,FT10,F8,F6,F4,AF4,Fp2,Fz,Cz,Pz,Oz,O1,O2,T8,P8,P6,P4,P2,CP6,CP2,CP1,CP5,TP8,TP10,P10,P6,PO4,PO3,O1,Oz,Pz,Cz,Fz
```

A 43-channel subset costs roughly the same as 4 — that's the point of the architecture.

## Expected output

Per-patch latent tokens: `(batch, patches, 256)` — 256 = 4 queries × 64-d embed:

```
encoded luna with eeg
  device: mps
  shape:  [1, 192, 256]   # ~192 patches over the recording
  dtype:  float32
```

## Gotchas

- **CC BY-ND 4.0**: you may use and redistribute the _unmodified_ weights (commercially too, with attribution) but not share fine-tuned variants.
- Without `loc` positions the model falls back to a linear default template — set a proper montage for best results.
- The Huge variant (311M) is not wired up; only Base ships in the manifest.
