From zero to a local brain-signal embedding in three commands. You need Python ≥ 3.12 and a recording file (`.fif`, `.edf`, `.npy`, … — see [recording formats](/docs/reference/formats/)).

## Install

OBrian is not on PyPI yet — install from the GitHub release assets below.

The recommended install pulls the Hugging Face downloader, the torch/MNE inference stack and the braindecode-family adapter support in one shot:

```bash
uv tool install 'obrian[hf,models,braindecode] @ https://github.com/hieudoanm/obrian/releases/download/latest/obrian.tar.gz'
```

With pip instead: `pip install 'obrian[hf,models,braindecode] @ https://github.com/hieudoanm/obrian/releases/download/latest/obrian.tar.gz'`. Prefer minimal? The base package alone gives you the CLI and registry — add extras as needed (`hf`, `models`, `braindecode`, `universal-brain`, `brainof`, `brainlm`, `serve`, `sdk`). Full table on the [downloads page](/downloads/).

## First run

```bash
# 1. see what's in the registry
obrian search

# 2. download a model (~/.obrian/models/)
obrian pull biot-six-datasets

# 3. encode a recording
obrian run biot-six-datasets -i recording.fif -m eeg -c Fp1,Fp2,Fpz
```

Expected output — the resolved device, output shape and dtype:

```
encoded biot-six-datasets with eeg
  device: cpu
  shape:  [1, 8, 160]
  dtype:  float32
```

Every encode also returns a [provenance](/docs/reference/provenance/) record. Use `--json` on any command for machine-readable output, and `obrian ps` to see what's currently loaded.

## Next steps

- Pick an interface: [CLI](/docs/interfaces/cli/), [Python SDK](/docs/interfaces/sdk/) or [REST API](/docs/interfaces/api/).
- Browse the [model catalog](/models/) — twelve foundation models across EEG, MEG, iEEG, fMRI and fNIRS.
- Serving others? `obrian serve` starts a local REST API on `127.0.0.1:11435`.
