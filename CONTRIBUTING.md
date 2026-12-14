# Contributing

See `packages/python/PLAN.md` for the roadmap and `packages/python/CONTRIBUTING.md` for Python conventions. Landing changes follow `packages/landing/AGENTS.md`. Keep changes small, typed, and tested.

## Cutting a release

Releases are semver (`vX.Y.Z` tags) cut locally with `scripts/github-action-pypi.sh`:

```bash
scripts/github-action-pypi.sh 0.0.1            # bump obrian → 0.0.1, changelog, commit, tag v0.0.1
scripts/github-action-pypi.sh 0.0.1 --push     # …and push master + tag
```

The script bumps `packages/python/pyproject.toml`, regenerates `uv.lock`, creates `packages/python/changelog/<version>.md` (fill in the TODO before pushing — PyPI releases are immutable), updates the `CHANGELOG.md` index, commits and tags. Pushing the `vX.Y.Z` tag triggers `.github/workflows/pypi.yaml`, which publishes `obrian` to PyPI via trusted publishing (OIDC) after approval on the `pypi` environment. `obrian-desktop` is not part of the release pipeline yet. Pushing `master` still produces the rolling `latest` GitHub release via CI.
