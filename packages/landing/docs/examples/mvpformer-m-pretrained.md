# MVPFormer-M — iEEG

MVPFormer-M, the large variant (d_model 2048, 24 layers, ~1.24B params) pretrained on a large iEEG corpus. **512 Hz, 20 s windows**; any 32 intracranial contacts work.

Checkpoint: `braindecode/mvpformer-m-pretrained`.

## Install

```bash
uv tool install 'obrian[hf,models,braindecode] @ https://github.com/hieudoanm/obrian/releases/download/latest/obrian.tar.gz'
obrian pull mvpformer-m-pretrained
```

## Input requirements

- Modality `ieeg`; any 32 channels (fixed count, any contact names)
- Resampled to 512 Hz automatically
- Minimum duration: **20 s** (10240 samples at 512 Hz)
- Scaling: per-channel p95 absolute

## Run

```bash
obrian run mvpformer-m-pretrained -i recording.fif -m ieeg
```

## Expected output

One embedding per window (verified on MPS):

```
shape:  [6, 2048]    # 120 s recording -> 6 windows
```

## Gotchas

- ~10 GB of weights; the largest adapter in the registry.
- 20 s windows are long; short recordings produce few or no windows.
