# Contributing

See `packages/python/PLAN.md` for the roadmap and `packages/python/CONTRIBUTING.md` for Python conventions. Landing changes follow `packages/landing/AGENTS.md`. Keep changes small, typed, and tested.

## Cutting a release

Releases are semver (`vX.Y.Z` tags) cut locally with `scripts/github-action-release.sh`:

```bash
scripts/github-action-release.sh 0.0.1                          # bump obrian → 0.0.1, changelog, commit, tag v0.0.1
scripts/github-action-release.sh 0.0.1 --desktop 0.0.1          # also bump obrian-desktop
scripts/github-action-release.sh 0.0.1 --push                   # …and push master + tag
scripts/github-action-release.sh 0.0.1 --pypi                   # …and publish to PyPI
```

The script bumps `packages/python/pyproject.toml`, regenerates `uv.lock`, creates `packages/python/changelog/<version>.md` (fill in the TODO before publishing — PyPI releases are immutable), updates the `CHANGELOG.md` index, commits and tags. `--pypi` builds wheel + sdist for `obrian` (and `obrian-desktop` when `--desktop` is given) and publishes via `uv publish`; set `PYPI_TOKEN`/`UV_PUBLISH_TOKEN` or configure keyring credentials first. Pushing `master` still produces the rolling `latest` GitHub release via CI; pushing a `vX.Y.Z` tag only runs CI validation — GitHub releases are not automated.
