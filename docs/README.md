# obrian — Product Specification

Product strategy · Functional requirements · Architecture · Data model · Delivery roadmap

> This document is the product-strategy source. The normative implementation set is [`00`–`12`](#normative-documents). Where this document and the numbered documents disagree on implementation detail, the numbered documents govern.

## Normative documents

| # | Document | Governs |
| --- | --- | --- |
| 00 | [`00-overview.md`](00-overview.md) | Product vision and scope |
| 01 | [`01-requirements.md`](01-requirements.md) | Functional/non-functional requirements |
| 02 | [`02-features.md`](02-features.md) | User-visible behaviour |
| 03 | [`03-user-stories.md`](03-user-stories.md) | User goals and acceptance scenarios |
| 04 | [`04-architecture.md`](04-architecture.md) | Package layout, adapter contract, runtime flow |
| 05 | [`05-data-model.md`](05-data-model.md) | BrainRecording, ModelManifest, filesystem state |
| 06 | [`06-api-specification.md`](06-api-specification.md) | CLI commands, REST endpoints, Python SDK |
| 07 | [`07-ui-ux-design.md`](07-ui-ux-design.md) | Landing site, terminal and desktop-app UX |
| 08 | [`08-tech-stack.md`](08-tech-stack.md) | Allowed technologies and dependency policy |
| 09 | [`09-testing-strategy.md`](09-testing-strategy.md) | Test layers, fixtures, acceptance criteria |
| 10 | [`10-implementation-plan.md`](10-implementation-plan.md) | Phased delivery plan |
| 11 | [`11-deployment.md`](11-deployment.md) | Packaging, CI, GitHub Pages |
| 12 | [`12-operations.md`](12-operations.md) | Operations: config, state, security, licences, troubleshooting |

---

## 1. Product vision

Run brain foundation models locally — the Ollama experience for EEG, MEG, iEEG, fMRI and fNIRS foundation models.

## 2. Target users

| Persona | Primary need | Desired outcome |
| --- | --- | --- |
| Neuroscience researcher | Run a foundation model on their recordings | `obrian pull` + `obrian run`, no glue code |
| ML engineer | Embed datasets through a stable API | Python SDK / REST `/api/encode` |
| Application developer | Serve models to other tools | `obrian serve` + `BrainClient` |

## 3. Scope and priorities

- **P0** — model registry, pull/list/run/rm lifecycle, `encode` task, Universal Brain + braindecode-family adapters, CLI, REST API, SDK.
- **P1** — more model adapters, remote manifest catalogue, additional tasks.
- **P2** — fine-tuning, distributed execution, workflow orchestration (explicitly out of scope per `packages/libs/obrian/PLAN.md`).

## 4. Functional requirements

See [`01-requirements.md`](01-requirements.md).

## 5. User journeys

### Journey A — Encode a recording

1. `obrian search` → pick `universal-brain-base`.
2. `obrian pull universal-brain-base` → checkpoint lands in `~/.obrian/models/`.
3. `obrian run universal-brain-base -i recording.fif -m eeg` → embeddings + provenance.

### Journey B — Serve to an app

1. `obrian serve --port 11435` (binds 127.0.0.1).
2. `BrainClient().encode("biot-six-datasets", "recording.fif")` → shape/dtype metadata.

## 6. Non-goals

Training, analysis pipelines, cloud inference, a replacement for MNE or PyTorch — see `00-overview.md` for the full boundary.
