# 01 — Requirements

## Functional requirements

| ID | Requirement |
| --- | --- |
| FR-1 | List/search models from the bundled manifest registry (`obrian search`, `--json`) |
| FR-2 | Download model checkpoints to `~/.obrian/models/<id>/` (`obrian pull`) |
| FR-3 | Show manifest metadata and adapter-reported info (`obrian show`, `obrian inspect`) |
| FR-4 | Run `encode` on a recording file; only `encode` exists today (`obrian run`) |
| FR-5 | Track loaded models across CLI/SDK/server (`obrian ps`, `runtime-state.json`) |
| FR-6 | Remove installed models (`obrian rm`, `--yes` to skip confirmation) |
| FR-7 | Serve the same lifecycle over REST on 127.0.0.1 (`obrian serve`, `/api/*`) |
| FR-8 | Python SDK: in-process `BrainRuntime` and remote `BrainClient` |
| FR-9 | Validate modality/device/input before inference; raise typed errors |
| FR-10 | Record provenance per encode: model version, checkpoint SHA-256, device, params |

## Non-functional requirements

| ID | Requirement |
| --- | --- |
| NFR-1 | Local-first: inference never requires a hosted service or account |
| NFR-2 | Reproducibility: weights hashed at pull time; preprocessing in provenance |
| NFR-3 | License awareness: manifest carries code/weights licences; weights keep their own terms |
| NFR-4 | Device priority: CUDA > MPS > CPU; torch optional — CPU-only without it |
| NFR-5 | Scientific correctness: no silent data modification; explicit channel selection only |
| NFR-6 | Python ≥ 3.12; heavy deps (torch, mne, braindecode) behind extras |
| NFR-7 | Extensibility: new model = new manifest + adapter, no core changes |
