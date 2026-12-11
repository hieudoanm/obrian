# MVPFormer-S — iEEG

MVPFormer-S is a generatively pretrained iEEG model (~74M params) trained on the SWEC dataset with a learned wavelet frontend. **512 Hz, 20 s windows**; any 32 intracranial contacts work.

Checkpoint: `braindecode/mvpformer-s-pretrained`.

## Install

```bash
uv tool install 'obrian[hf,models,braindecode] @ https://github.com/hieudoanm/obrian/releases/download/latest/obrian.tar.gz'
obrian pull mvpformer-s
```

## Input requirements

- Modality `ieeg`; any 32 channels (fixed count, any contact names)
- Resampled to 512 Hz automatically
- Minimum duration: **20 s** (10240 samples at 512 Hz)
- Scaling: per-channel p95 absolute

## Run

```bash
obrian run mvpformer-s -i recording.fif -m ieeg
```

## Expected output

One embedding per window (verified on MPS):

```
shape:  [6, 768]    # 120 s recording -> 6 windows
```

## Gotchas

- SWEC-style iEEG: grid/strip contacts, not EEG caps — use `.fif` with `ieeg` channel types.
- 20 s windows are long; short recordings produce few or no windows.
