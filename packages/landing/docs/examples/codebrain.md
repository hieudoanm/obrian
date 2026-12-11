# CodeBrain — EEG

CodeBrain (Ma et al., ICLR 2026) is a two-stage EEG foundation model: a decoupled time/frequency tokenizer plus an EEGSSM backbone combining multi-scale convolutions and sliding-window attention. **200 Hz, fixed 19-channel 10-10 montage (C3..T6, old T3/T4/T5/T6 nomenclature), 30 s windows**, ~106.6M params, BSD-3 weights. Pretrained on TUEG (~9,246 h).

Checkpoint: `braindecode/codebrain-pretrained`.

## Install

```bash
uv tool install 'obrian[hf,models,braindecode] @ https://github.com/hieudoanm/obrian/releases/download/latest/obrian.tar.gz'
obrian pull codebrain
```

## Input requirements

- Modality `eeg`; all 19 montage channels present (matched by name, reordered automatically; extra channels dropped)
- Note the **old nomenclature**: T3, T4, T5, T6 — not T7/T8/P7/P8
- Resampled to 200 Hz automatically
- Minimum duration: **30 s** (6000 samples at 200 Hz)
- Scaling: microvolts / 100 (CBraMod-family TUEG norm)

## Run

```bash
obrian run codebrain -i recording.fif -m eeg
```

## Expected output

One 200-d embedding per 30 s window (verified on MPS):

```
shape:  [4, 200]    # 120 s recording -> 4 windows
```

## Gotchas

- 30 s windows are the longest in the catalogue — short epochs are dropped entirely. For 5 s epochs use EEG-DINO.
- ~107M params and 852 MB of weights — the heaviest model here.
