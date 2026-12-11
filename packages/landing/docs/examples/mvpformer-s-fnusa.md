# MVPFormer-S-FNUSA — iEEG

MVPFormer-S generatively pretrained on the FNUSE iEEG dataset (~74M params) with a learned wavelet frontend. **512 Hz, 20 s windows**; any 32 intracranial contacts work.

Checkpoint: `braindecode/mvpformer-s-fnusa`.

## Install

```bash
uv tool install 'obrian[hf,models,braindecode] @ https://github.com/hieudoanm/obrian/releases/download/latest/obrian.tar.gz'
obrian pull mvpformer-s-fnusa
```

## Input requirements

- Modality `ieeg`; any 32 channels (fixed count, any contact names)
- Resampled to 512 Hz automatically
- Minimum duration: **20 s** (10240 samples at 512 Hz)
- Scaling: per-channel p95 absolute

## Run

```bash
obrian run mvpformer-s-fnusa -i recording.fif -m ieeg
```

## Expected output

One embedding per window (verified on MPS):

```
shape:  [6, 768]    # 120 s recording -> 6 windows
```

## Gotchas

- Use `.fif` with `ieeg` channel types — grid/strip contacts, not EEG caps.
- 20 s windows are long; short recordings produce few or no windows.
