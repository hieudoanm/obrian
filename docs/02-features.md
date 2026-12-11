# 02 — Features

User-visible behaviour, grouped by surface.

## CLI (`obrian`)

| Command | Behaviour |
| --- | --- |
| `obrian version` | Print `obrian <version>` |
| `obrian search [q]` | Rich table (name, version, modalities, capabilities, status, licence) or `--json`; query matches id/name/description/modality |
| `obrian pull <id>` | Download all manifest artifacts into `~/.obrian/models/<id>/checkpoints/`; writes `manifest.yaml`, `metadata.json` (incl. checkpoint SHA-256); refuses if already installed |
| `obrian list` | Installed models with size; `--json` |
| `obrian show <id>` | Manifest summary: version, provider, modalities, capabilities, status, licences, devices, installed flag |
| `obrian inspect <id>` | Metadata-only: manifest, pull-time integrity, unloaded `get_info()`; never downloads weights, creates a runtime or loads a checkpoint. `--runtime` opts into loading + live diagnostics (always unloads). Structured adapter errors, `--json` |
| `obrian run <id>` | `-i/--input` recording (`.fif .edf .bdf .vhdr .snirf .nir .hdr .npy .npz`), `-m/--modality`, `-t/--task` (only `encode`), `-d/--device` (`cpu/mps/cuda[:N]/auto`), `-c/--channels` comma list, `-o/--output` `.npz`, `--metadata` JSON, `--json`. Unloads the model afterwards |
| `obrian ps` | Models loaded by live processes only — state is pid-tagged, stale entries from crashed servers are hidden |
| `obrian rm <id>` | Delete install dir; prompts unless `-y/--yes` |
| `obrian serve` | `--host` (default `127.0.0.1`), `--port` (default `11435`), `--allow-remote` + mandatory `--api-key` for non-loopback binds (`--allow-insecure-remote` dev escape), `--input-dir` allowlist; needs `[serve]` extra |

Errors print `error: <msg>` to stderr and exit 1; usage errors exit 2 (typer default). Every registry-facing command supports `--json`.

## REST API (`obrian serve`)

See [`06-api-specification.md`](06-api-specification.md) — `/api/version`, `/api/health`, `/api/models`, `/api/models/{id}`, `/api/models/{id}/load`, `/api/models/{id}/unload`, `/api/encode`. `OpenBrainError` → HTTP 400; missing model → 404; bad request body → 422.

## Python SDK

- `BrainRuntime(config=None)` — in-process: `list_models()`, `get_model()`, `device_info()`, `load(id, device)`, `unload(id)`, `loaded_ids()`; `ModelHandle.encode(recording, **kwargs)` returns `{model, model_version, task, output, metadata, provenance}`.
- `BrainClient(base_url)` — httpx wrapper for the REST API; `encode()` returns metadata + output shape/dtype (raw tensors stay server-side).

## Model adapters

| id | Family | Modalities | Notes |
| --- | --- | --- | --- |
| `universal-brain-base` | Meta UB base | eeg, meg, ieeg, fnirs, fmri | own adapter, needs `universal-brain` extra |
| `bendr` | braindecode | eeg | 20 ch, 250 Hz, 4 s windows, min-max scale |
| `biot-six-datasets` | braindecode | eeg | 18 ch, 200 Hz, 5 s windows, p95 scale |
| `brainbert` | braindecode | eeg | shared `BraindecodeEegAdapter` pipeline |
| `brant` | braindecode | eeg | same pipeline |
| `cbramod` | braindecode | eeg | same pipeline |
| `labram` | braindecode | eeg | channel-name matching |
| `eegpt` | braindecode | eeg | 62-ch fixed montage, 256 Hz |
| `codebrain` | braindecode | eeg | 19 ch, 200 Hz, 30 s windows |
| `neurorvq` | braindecode | eeg | 19 ch, 200 Hz, 4 s windows |
| `eegdino-small` | braindecode | eeg | 19 ch, 200 Hz, 5 s windows |
| `eegdino-medium` | braindecode | eeg | same pipeline, medium checkpoint |
| `epint` | braindecode | eeg | channel-independent, 256 Hz, 12 s |

All adapters require the `braindecode` extra except `universal-brain`, which needs its own extra. All manifests are `status: experimental`.
