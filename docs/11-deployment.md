# 11 — Deployment

How each artifact is built and released.

## `obrian` package → PyPI

- Workflow: `.github/workflows/pypi.yaml`, triggers: push of `v*` tags and
  `workflow_dispatch`.
- Steps: checkout → `astral-sh/setup-uv` → read version from
  `packages/libs/obrian/pyproject.toml` → skip if that version is already on
  PyPI → `uv build` → publish.
- Publishing uses **trusted publishing** (OIDC `id-token: write`): the PyPI
  publisher is registered with workflow filename `pypi.yaml` and environment
  `pypi`; the job waits on the environment's required-reviewer approval before
  uploading. No API tokens in the repo.
- Only `obrian` ships to PyPI. The desktop app (`obrian-desktop`) and the
  landing site are **not** part of the release pipeline yet.
- Version bump procedure: update `version` in
  `packages/libs/obrian/pyproject.toml`, tag `v<version>` on the release commit,
  push the tag. `RELEASE.md` carries the release-facing model catalogue; the
  package's own long description is `packages/libs/obrian/README.md` (`readme`
  in `pyproject.toml`).

## Landing site → GitHub Pages

- Workflow: `.github/workflows/ci-landing.yaml` —
  `pnpm install --frozen-lockfile`, `lint`, `typecheck`, `vitest --coverage`,
  `next build` (static export → `packages/landing/out/`).
- `pages` job (or the repo's Pages deploy step) uploads `out/`; site serves at
  `https://hieudoanm.github.io/obrian/` with `basePath`/`assetPrefix` `/obrian`.
- Every model-fact page is generated at build time by
  `scripts/generate-models.mjs` from the bundled manifest — site data cannot
  drift from the package.

## OBrian Desktop → run from source (no binary yet)

```bash
cd packages/apps/cross/qt
uv sync --group dev
uv run obrian-desktop          # or: make run
```

`[tool.uv.sources]` points `obrian` at `../../libs/obrian`, so the app always
runs against the working tree. Qt runtime libraries are needed on Linux (CI
installs them for tests; see `ci-desktop.yaml`). macOS/Windows run the
wheel-built `PySide6` directly. Installer/`pyinstaller` bundling is
unimplemented — see Phase 6 of `10-implementation-plan.md`.

## Workers / batch jobs

- `.github/workflows/workers.yaml` is `workflow_dispatch`-only: leaderboard legs
  (one job per benchmark task; EEG shards 10 ways and merges via `bench-merge`)
  and the per-model SDK script matrix (`cpu`/`mps` devices, `OBRIAN_DEVICE`
  env).
- These are heavyweight verification runs (6 h timeouts), not part of merge CI —
  they exist to grow `hardware_verified` evidence and leaderboard JSON.

## Environments & secrets

| Surface                    | Needs                                                           |
| -------------------------- | --------------------------------------------------------------- |
| PyPI publish               | GitHub `pypi` environment approval; OIDC only                   |
| Pages deploy               | `GITHUB_TOKEN` (built-in)                                       |
| Workers                    | HF token only if gated models are added; none currently         |
| `obrian serve` (user-side) | optional API key + input-dir allowlist — see `12-operations.md` |
