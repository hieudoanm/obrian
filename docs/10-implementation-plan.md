# 10 — Implementation plan

Phased delivery of the OBrian product surface. Each phase ships behind the same acceptance gates: docs updated, tests green, `verification` levels declared honestly per manifest.

## Phase 1 — Core runtime (delivered)

- `obrian` package: registry + YAML manifests, `ModelManager` (transactional HF pulls, SHA-256 checkpoint hashes), `BrainRuntime`/`ModelHandle` lifecycle, `BrainRecording` + `data/formats` loaders (numpy + MNE, metadata-only), `BrainResult` with provenance, device detection, exceptions hierarchy.
- CLI: `version/search/pull/list/show/inspect/ps/rm/run/serve`.
- Tests: Tier-1 unit + Tier-2 adapter-contract suite.

## Phase 2 — Model breadth (delivered)

- ~90 manifests across families: BraindecodeEegAdapter subclasses (`_shared.py`/`braindecode_base.py` shared pipeline), Universal Brain, BrainOf, BrainLM, CortexMAE, BrainGFM, Brain-Semantoks, fMRI-LM, SPERA/NeuralACE-EEG, SpotR, MendR, EEG-ViT/JEPA variants, fBERT, PanLUNA, NeuroSTORM, BrainDiT, Omni-fMRI, BrainJEPA.
- Per-modality `verification` levels declared per manifest.

## Phase 3 — Server & SDK (delivered)

- `obrian serve`: FastAPI `create_app()` — model/encode endpoints, `OpenBrainError` → 400, auth (API key), input-dir allowlist, 10 MB body cap, `request_id`.
- `BrainClient`/`AsyncBrainClient` (`[sdk]` extra) — typed remote errors, shared `_Endpoints`.
- `BrainPipeline`, `BrainComparator`, `BrainDataset` (lazy), Benchmark Lab + leaderboard (`[benchmark]` extra).

## Phase 4 — Distribution & site (delivered)

- PyPI publish via `pypi.yaml` trusted publishing on `v*` tags (environment-gated).
- `packages/landing`: static-export Next.js site → GitHub Pages (`/obrian` basePath).
- `RELEASE.md` maintains the release-facing model catalogue (mirrors the manifest table for the PyPI project page).

## Phase 5 — OBrian Desktop (delivered)

- PySide6/QML app over `DesktopSDK` — Overview, Models (registry browser + install/load/unload/remove + compatibility verdicts), Recordings Explorer (library, filters, tabbed detail, windowed signal viewer, annotations, compare, operations), Experiments wizard (run → `.obrian` result bundles), Settings.
- Architecture hardening: per-page controller packages and QML component splits (≤200-line files), SQLite state (`desktop/state.db`, versioned migrations, legacy `state.json` import), unified `ctx.tasks` background-task system with persisted history, shared `RecordingReader` cache, file-integrity checksums.
- New pages: Datasets (BIDS/plain scanner + NIfTI slice viewer), Workbench (preprocessing pipeline editor → `.npy` export), Benchmark Lab (`obrian.benchmark` runner), Studio (matplotlib figure rendering of recordings and `.obrian` bundles), Tasks (task center).
- Remaining desktop roadmap: batch experiments, representation/evaluation workflows, interactive (non-static) visualizations, result comparison dashboards.

## Phase 6 — Hardening (ongoing)

- `workers.yaml` manual matrix expanding `hardware_verified` coverage (currently one modality per model on MPS; CPU/CUDA paths implemented but unverified).
- Desktop distribution (installer/binary bundle) — currently run-from-source via `uv run obrian-desktop`.
- NIfTI/CIFTI ingestion for fMRI models remains an open scientific boundary, not scheduled.
