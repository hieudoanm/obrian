# Contributing

See `packages/libs/obrian/PLAN.md` for the roadmap and `packages/libs/obrian/CONTRIBUTING.md` for Python conventions. Landing changes follow `packages/landing/AGENTS.md`. Keep changes small, typed, and tested.

## Cutting a release

Releases are semver (`vX.Y.Z` tags). Bump the version yourself, then cut the release with `scripts/github-action-pypi.sh`:

1. Set `version = "X.Y.Z"` in `packages/libs/obrian/pyproject.toml` and run `uv lock` in `packages/libs/obrian`.
2. Write `packages/libs/obrian/changelog/X.Y.Z.md` and add its index entry to `packages/libs/obrian/CHANGELOG.md`.
3. `scripts/github-action-pypi.sh X.Y.Z --push` — validates version/changelog/tag/PyPI, commits and tags `vX.Y.Z`, then pushes.

Pushing the `vX.Y.Z` tag triggers `.github/workflows/pypi.yaml`, which publishes `obrian` to PyPI via trusted publishing (OIDC) after approval on the `pypi` environment. `obrian-desktop` is not part of the release pipeline yet. Pushing `master` still produces the rolling `latest` GitHub release via CI. Released versions are immutable — the script refuses to re-tag or re-publish.
