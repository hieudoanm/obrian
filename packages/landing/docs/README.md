obrian runs multiple brain foundation models — the Ollama experience for EEG, MEG, iEEG, fMRI and fNIRS. One runtime, three interfaces: a `obrian` CLI, a Python SDK, and a local REST API. Source: [github.com/hieudoanm/obrian](https://github.com/hieudoanm/obrian).

New here? Start with the [Quickstart](/docs/guides/quickstart/), then pick an interface below. Model facts live on the [models page](/models/); install options on [downloads](/downloads/).

## Guides

<!-- component:Guides -->

## Architecture

<!-- component:ArchitectureDiagram -->

- **Registry** — YAML manifests bundled in the package; no network needed to discover models.
- **Model manager** — downloads checkpoints to `~/.obrian/models/<id>/`, hashes them, tracks installed/loaded state.
- **Adapters** — one class per model wrapping its original implementation; preprocessing is explicit and recorded.
- **Provenance** — every encode returns a reproducibility record (versions, hashes, device, params).
