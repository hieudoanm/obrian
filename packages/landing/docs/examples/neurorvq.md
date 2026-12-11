# NeuroRVQ — EEG

NeuroRVQ (Barmpas et al., 2026) is a multi-scale biosignal tokenizer: four temporal convolution scales feeding a shared transformer. **200 Hz, fixed 19-channel 10-20 montage (Fp1..O2), 4 s windows**, ~5.9M params. Weights are **CC BY-NC 4.0 — non-commercial use only**.

Checkpoint: `braindecode/neurorvq-eeg-pretrained`.

## Install

```bash
uv tool install 'obrian[hf,models,braindecode] @ https://github.com/hieudoanm/obrian/releases/download/latest/obrian.tar.gz'
obrian pull neurorvq
```

## Input requirements

- Modality `eeg`; all 19 montage channels present (matched by name, reordered automatically; extra channels dropped)
- Resampled to 200 Hz automatically
- Minimum duration: **4 s** (800 samples at 200 Hz)
- Scaling: per-channel p95 absolute (adapter-chosen — the upstream norm is not published; recorded in provenance)

## Run

```bash
obrian run neurorvq -i recording.fif -m eeg
```

## Expected output

Per-window multi-scale token features (verified on MPS):

```
shape:  [30, 60800]    # 120 s recording -> 30 windows
```

The 60,800-d output is wide — it's the flattened multi-scale token map, not a pooled embedding. Downstream heads are expected to reshape it.

## Gotchas

- Non-commercial licence — check before shipping anything.
- The output dimensionality is unusual; pool or project before comparing across models.
