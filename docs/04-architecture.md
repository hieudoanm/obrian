# 04 — Architecture

All implementation lives in `packages/libs/obrian/src/obrian/` (Python ≥ 3.12, src layout, hatchling wheel). `packages/landing` is a static Next.js site with no runtime coupling.

## Module map

```text
obrian/
├── cli/main.py            # typer app: version/search/pull/list/show/inspect/ps/rm/run/serve
├── core/
│   ├── config.py          # Config — everything under ~/.obrian (OBRIAN_HOME override)
│   ├── registry.py        # Registry — loads manifests/*.yaml (+ optional extra dirs)
│   ├── model_manager.py   # ModelManager — pull/list/rm, hashes, loaded-state file
│   ├── runtime.py         # BrainRuntime + ModelHandle — lazy load, encode, provenance
│   ├── downloader.py      # HF snapshot_download per artifact → checkpoints/<name>/
│   ├── device.py          # detect_device — CUDA > MPS > CPU, torch optional
│   ├── provenance.py      # collect_provenance — metadata-only execution record
│   └── exceptions.py      # OpenBrainError hierarchy (typed errors)
├── data/
│   ├── recording.py       # BrainRecording pydantic model (opaque `data` payload)
│   └── formats/           # load_recording — .npy/.npz (numpy) and MNE formats; metadata only
├── models/
│   ├── manifest.py        # ModelManifest/Artifact/Requirements/LicenseInfo (pydantic)
│   ├── base.py            # BaseModelAdapter ABC — load/unload/validate_input/encode/get_info
│   ├── loader.py          # load_adapter — importlib from manifest.adapter.{module,class}
│   └── adapters/
│       ├── _shared.py             # shared EEG pipeline: read/select/resample/scale/window
│       ├── braindecode_base.py    # BraindecodeEegAdapter — subclass declares constants
│       ├── universal_brain/       # standalone adapter (Meta UB, own preprocessing)
│       └── {bendr,biot-six-datasets,brainbert,brant,cbramod,labram,eegpt,codebrain,neurorvq,eegdino-small,epint}/  # thin BraindecodeEegAdapter subclasses
├── manifests/             # model yaml manifests (force-included)
├── api/app.py             # create_app() — FastAPI, OpenBrainError → 400
└── sdk/client.py          # BrainClient — httpx wrapper over /api/* ([sdk] extra)
```

## Request flow (`obrian run` / `POST /api/encode`)

1. `load_recording(path)` → `BrainRecording` (format inferred from suffix; loaders extract metadata only — never resample/filter).
2. `BrainRuntime.load(id, device)` → manifest (installed-only) → `detect_device` → supported-device check → `load_adapter` → `adapter.load(device)` → `ModelHandle` cached in `_loaded` and marked in `runtime-state.json`.
3. `handle.encode(recording)` → capability check (`encode`) → modality check → `validate_recording` → `adapter.validate_input` → `adapter.encode` → result dict `{model, model_version, task, output, metadata, provenance}`.
4. REST wraps the same path; tensor payloads are described by shape/dtype, never serialized.

## Design rules (from PLAN.md, enforced in code)

- Model-native execution: adapters wrap upstream code (`universal_brain` package, `braindecode.models.*`); obrian never reimplements model math.
- Explicit compatibility: modality/device/channel validation raises typed errors; `--channels` is the only sanctioned channel selection.
- Provenance over payloads: record hashes/metadata, never recording contents.
- Optional deps stay optional: torch/mne/braindecode/hf behind extras; `Config` degrades to CPU-only without torch.
