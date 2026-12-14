Everything lives under one root directory. There is no config file to edit today — `config.yaml` is reserved; behavior is driven by env vars, CLI flags and manifest declarations.

## Root directory

Default: `~/.obrian/`. Override with the `OBRIAN_HOME` environment variable, or pass a custom `Config(root=...)` in Python.

## Directory layout

```text
~/.obrian/
├── config.yaml            # reserved — not read yet
├── models/
│   ├── registry.json      # installed-model registry
│   └── <id>/
│       ├── manifest.yaml        # snapshot at pull time
│       ├── metadata.json        # licence + checkpoint_sha256
│       └── checkpoints/         # HF snapshot files
├── cache/                 # reserved
├── logs/                  # reserved
└── runtime-state.json     # {"loaded": [{model, device}]}
```

`obrian pull` writes the manifest snapshot and metadata so an installed model keeps working even if the bundled registry changes.

## Environment

| Variable | Effect |
| --- | --- |
| `OBRIAN_HOME` | Move the entire runtime root (models, state, cache); legacy `OPEN_BRAIN_HOME` still honoured |
| `OBRIAN_DEVICE` | Default device for `load()`/`run` when no `-d` flag is given (default `auto`) |
| `OBRIAN_API_URL` | Default server URL for `BrainClient` (default `http://127.0.0.1:11435`) |
| `OBRIAN_TIMEOUT` | Default request timeout in seconds for the client (default `600`) |
| `OBRIAN_API_KEY` | Bearer/X-API-Key credential for `obrian serve --api-key` and client auth |

Model downloads go through `huggingface_hub`, so standard HF env vars apply (`HF_HOME` for the HF cache, `HF_TOKEN` for gated repos).

## Devices

Every `load()`/`run -d` accepts `cpu`, `mps`, `cuda` or `auto` (default). Resolution order for `auto`: **CUDA → MPS → CPU**. Without torch installed, only `cpu` is reported.

The resolved device must appear in the manifest's `supported_devices` — all current models declare cpu/mps/cuda. A mismatch raises `ValidationError`.

## Runtime state

`runtime-state.json` records which models are loaded and on which device. The CLI (`obrian ps`), the SDK and the REST server (`/api/health`) all read the same file — a model loaded via one interface is visible to the others.
