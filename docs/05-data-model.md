# 05 — Data model

## BrainRecording (`data/recording.py`)

Pydantic model — the single input type every adapter consumes:

| Field           | Type            | Notes                                    |
| --------------- | --------------- | ---------------------------------------- |
| `data`          | `Any`           | opaque payload: file path or ndarray     |
| `modality`      | `str`           | `eeg`, `meg`, `ieeg`, `fmri`, `fnirs`, … |
| `sampling_rate` | `float \| None` | Hz                                       |
| `channel_names` | `list[str]`     |                                          |
| `channel_types` | `list[str]`     |                                          |
| `units`         | `str \| None`   |                                          |
| `source_path`   | `Path \| None`  | original file                            |
| `source_format` | `str \| None`   | `numpy`, `mne`, …                        |
| `metadata`      | `dict`          | shape/dtype for numpy; MNE picks for mne |

`load_recording` supports `.npy`/`.npz` (numpy) and `.fif/.edf/.bdf/.vhdr/ .snirf/.nir/.hdr` (MNE auto-detect). Format loaders never modify data.

## ModelManifest (`models/manifest.py`)

YAML → pydantic. Fields: `id`, `name`, `version`, `provider`, `description`, `source`, `architecture`, `modalities[]`, `capabilities[]` (only `encode` today), `adapter.{module,class}`, `artifacts[]` (`name`, `source` [`huggingface|url|local`], `repository`, `revision`, `filename`), `requirements.{python,dependencies[]}`, `license.{code,weights}`, `supported_devices[]` (default cpu/mps/cuda), `status` (`stable|experimental|deprecated`).

## Filesystem state (`~/.obrian/`, `OBRIAN_HOME` override)

```text
~/.obrian/
├── config.yaml            # reserved; Config currently env/arg only
├── models/<id>/
│   ├── manifest.yaml      # snapshot written at pull time
│   ├── metadata.json      # id/version/license + checkpoint_sha256 map
│   └── checkpoints/<artifact>/   # HF snapshot files
├── cache/                 # reserved
├── logs/                  # reserved
├── runtime-state.json     # {"loaded": [{"model": id, "device": dev, "pid": …}]} — pid-tagged
└── desktop/state.json     # OBrian Desktop state (see below)
```

`checkpoint_hashes()` SHA-256s weight files (`.safetensors .bin .pt .pth .ckpt .h5`, skipping `.cache`) under `checkpoints/` once at pull time.

## Desktop state (`~/.obrian/desktop/state.json`)

Written by `obrian-desktop` (`DesktopState`); the SDK never reads it.

| Key | Contents |
| --- | --- |
| `recordings[]` | Library entries: `id`, `name`, `path` (absolute pointer — file is never moved), `modality`, cached inspection fields (`format`, `sfreq`, `n_channels`, `n_samples`, `duration_s`, `file_size`, `subject`, `session`, `task`), `status`/`status_detail` (`unknown\|ok\|error`; missing is computed live), `last_opened`, `derived_from`, `metadata` bag (`shape`, `dtype`, `units`, `has_positions`, `n_events`, `channel_types`) |
| `annotations` | Per-recording user markers `{id, onset_s, duration_s, text, created_at, updated_at}` — app state only, never inside source files |
| `activity[]` | Capped (50) audit log: imports, exports, annotations, relinks, removals |
| `settings` | `theme` (`dark`/`light`/`system`), `default_device`, `output_dir`, `examples_seeded` |

File-native events/annotations are read live from recordings at display time and merged with user annotations — they are not copied into state.

## Encode result

```python
{
  "model": str, "model_version": str, "task": "encode",
  "output": Any,                      # adapter-defined (dict w/ embeddings+shape or tensor)
  "metadata": {"modality", "device", "duration_seconds"},
  "provenance": {model_id, model_version, checkpoint_hash,
                 device, input_format, modality, sampling_rate,
                 preprocessing?, inference_params?},
}
```
