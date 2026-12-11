# Brain-OF — EEG / MEG / fMRI

Brain-OF (Guo et al., NeurIPS 2026) is an omnifunctional foundation model jointly pretrained on fMRI + EEG + MEG (5.87M samples). **47.5M params, 256-d embeddings**, code Apache-2.0 / weights CC-BY-NC 4.0.

The standout feature: its ARNESS sampler accepts **any channel count** — no `-c` gymnastics, no fixed montage. The adapter windows the time axis to stay inside the 2048-token budget (`channels × ceil(T/64) ≤ 2048`).

Checkpoint: `han-ning/Brain-OF-Base` (~196 MB — small for a tri-modal model).

## Install

```bash
uv tool install 'obrian[hf,models,brainof] @ https://github.com/hieudoanm/obrian/releases/download/latest/obrian.tar.gz'
obrian pull brainof
```

## Input requirements

- EEG/MEG: MNE files (`.fif`, `.edf`, …) — channel picks cover `eeg`, `meg`, `ieeg`, `ecog`, `fnirs`
- fMRI: a `(ROIs, time_points)` float array as `.npy` — e.g. A424-parcellated BOLD `(424, T)`
- Any channel count for electrophysiology
- Windows are computed automatically from the token budget; scaling per the upstream transform pipeline (vendored verbatim)

## Run — EEG

```bash
obrian run brainof -i resting.fif -m eeg
```

## Run — MEG

```bash
obrian run brainof -i meg_raw.fif -m meg
```

## Run — fMRI

```bash
# bold_a424.npy: shape (424, n_trs), float32
echo '{"sampling_rate": 0.5}' > bold_a424.json   # optional TR sidecar
obrian run brainof -i bold_a424.npy -m fmri
```

## Expected output

One 256-d embedding per time window:

```
# verified inference on MPS (EEG only):
#   EEG 18ch   -> (1, 256)
#   EEG 512ch  -> (2, 256)   <- time-axis windowing kicked in
# MEG / fMRI are implemented but not yet inference-verified:
#   MEG        -> (3, 256)
#   fMRI .npy  -> (1, 256)
```

## Gotchas

- Only the **EEG** path has been run end-to-end (MPS). MEG and fMRI are implemented and covered by weight-free tests, but inference has not been verified for them.
- fMRI input must already be parcellated to ROI time series — raw 4D volumes aren't supported (same limitation as BrainLM).
- High channel counts shrink the per-window time span to fit 2048 tokens — a 512-ch EEG recording got 2 windows where an 18-ch one got 1. Check `provenance.inference_params.window_timepoints`.
- Only the Base checkpoint is wired up; Large/Huge/Giant exist upstream (331M–9B params) but aren't packaged.
- Non-commercial weights (CC-BY-NC).
