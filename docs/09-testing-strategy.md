# 09 — Testing strategy

Test layers, fixtures and acceptance criteria. The governing rule: **no test may
require real model weights** — weight-dependent verification lives in executed
example scripts, not CI.

## Layers

| Tier                 | What                                                                                              | Where                                                               | Gate                                                                |
| -------------------- | ------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------- | ------------------------------------------------------------------- |
| 1 — Unit             | Pure logic: registry, config, device detection, provenance, formats, state, controllers           | `packages/libs/obrian/tests/unit/`, `packages/apps/cross/qt/tests/` | pytest, coverage gates below                                        |
| 2 — Adapter contract | Every manifest loads its adapter class and satisfies the `BaseModelAdapter` interface weight-free | `test_adapter_contract.py`                                          | same suite                                                          |
| 3 — Real inference   | Executed per-model scripts + notebooks on real hardware (MPS)                                     | `examples/models/single/**/*.py`, `all.ipynb`, `sdk-tour.ipynb`     | manual / `workers.yaml` (cpu+mps matrix)                            |
| Landing              | Component + page tests, screenshot e2e                                                            | `packages/landing/src/**/__tests__`, `e2e/`                         | vitest (90% cov on lines/functions/branches/statements), Playwright |

## Commands (mirror CI exactly)

```bash
# libs/obrian — canonical env
cd packages/libs/obrian
uv sync --frozen --extra dev --extra serve --extra sdk --extra hf --extra benchmark
uv run pytest --cov=obrian --cov-report=term-missing --cov-fail-under=90
uv run ruff check . && uv run ruff format --check .

# desktop
cd packages/apps/cross/qt
uv sync --group dev
QT_QPA_PLATFORM=offscreen uv run pytest -q --cov=obrian_desktop --cov-fail-under=90
uv run ruff check . && uv run ruff format --check .

# landing (repo root, pnpm workspace)
pnpm install
pnpm --filter @obrian/landing run lint
pnpm --filter @obrian/landing run typecheck
pnpm --filter @obrian/landing run test:coverage   # 90% thresholds
pnpm --filter @obrian/landing run build           # static export → out/
```

CI: `ci-python.yaml` runs the lib suite on Python 3.12/3.13/3.14 with the
canonical extras; `ci-desktop.yaml` runs ruff + offscreen pytest on
ubuntu-latest (Qt runtime libs installed); `ci-landing.yaml` runs
lint/typecheck/vitest/build; `pypi.yaml` publishes on `v*` tags; `workers.yaml`
is manual-only (leaderboard legs + per-model scripts).

## Fixtures and doubles

- `OBRIAN_HOME` is redirected to a tmp dir in every test (`obrian_home` fixture)
  — tests never touch `~/.obrian`.
- `FakeSDK` (desktop tests) is a duck-typed stand-in recording calls and
  returning canned `inspect_file`/`read_window`/`load_recording` payloads;
  `FakeRecording` mimics `findings()`/`info()`.
- `pytest-qt` drives real QML: `build_engine(ctx)` loads `Main.qml` offscreen;
  `qtbot.waitUntil` polls controller state after worker tasks.
- torch/mne-dependent lib tests skip cleanly without the `models` extra;
  coverage omits `vendor/`, `models/adapters/`, `benchmark/tasks_*.py` (live
  dataset downloads).

## Conventions

- New adapters ship with a Tier-2 contract test; new CLI/REST surface ships with
  `test_cli.py`/`test_api.py` cases including `--json` output.
- Desktop controller tests must cover: filter/sort correctness, async task
  success _and_ failure paths, and state round-trips (annotations, relink,
  import).
- QML changes are verified by the engine-load test (`engine.rootObjects()`
  non-empty) plus targeted controller tests;
  `packages/apps/cross/qt/e2e/capture.py` can render every page in both themes
  offscreen, with optional ffmpeg video capture. Generated captures are
  gitignored.
- Manifests declare per-modality `verification` honestly: `implemented` /
  `tested` / `inference_verified` / `hardware_verified` — tests assert claims
  match what was actually run.
