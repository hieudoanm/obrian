#!/usr/bin/env bash
# Upload an already-built packages/libs/obrian/dist/ to PyPI, then publish the
# matching GitHub release with packages/libs/obrian/changelog/<version>.md as
# the release notes.
#
# NOTE: for cutting a new semver release use scripts/github-action-pypi.sh
# instead — this script only re-uploads whatever is currently in dist/ (e.g.
# after a manual `uv build`), it does not bump versions.
#
# Usage:
#   ./scripts/pypi-release.sh                  # prerelease checks, then upload
#   ./scripts/pypi-release.sh --dry-run        # prerelease checks only (alias for prerelease script)
#   ./scripts/pypi-release.sh --skip-existing  # upload even if the version is already on PyPI
#   extra args are passed through to `uv publish` (e.g. --publish-url testpypi)
#
# Requires: PyPI credentials via UV_PUBLISH_TOKEN / PYPI_TOKEN, or uv keyring
#           credentials (see `uv publish --help`).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PKG_DIR="$REPO_ROOT/packages/libs/obrian"
DIST="$PKG_DIR/dist"
PRERELEASE="$REPO_ROOT/scripts/pypi-prerelease.sh"

SKIP_EXISTING=0
EXTRA_ARGS=()
for arg in "$@"; do
  case "$arg" in
    --skip-existing) SKIP_EXISTING=1 ;;
    *) EXTRA_ARGS+=("$arg") ;;
  esac
done

echo "==> Prerelease checks"
"$PRERELEASE"

# Read name/version from pyproject.toml
read -r NAME VERSION < <(python3 - "$PKG_DIR/pyproject.toml" <<'PY'
import sys, tomllib
with open(sys.argv[1], "rb") as f:
    p = tomllib.load(f)["project"]
print(p["name"], p["version"])
PY
)
echo "==> Releasing $NAME $VERSION"

# Refuse to upload a version that already exists on PyPI (twine would fail anyway)
if [[ "$SKIP_EXISTING" -eq 0 ]]; then
  EXISTS=$(curl -sf "https://pypi.org/pypi/$NAME/$VERSION/json" -o /dev/null && echo yes || echo no)
  if [[ "$EXISTS" == "yes" ]]; then
    echo "ERROR: $NAME $VERSION is already on PyPI." >&2
    echo "Bump the version in packages/libs/obrian/pyproject.toml, or pass --skip-existing." >&2
    exit 1
  fi
fi

token_args=()
if [[ -n "${PYPI_TOKEN:-${UV_PUBLISH_TOKEN:-}}" ]]; then
  token_args+=(--token "${PYPI_TOKEN:-$UV_PUBLISH_TOKEN}")
fi

echo
echo "==> Uploading dist/obrian-* to PyPI"
(cd "$PKG_DIR" && uv publish "${token_args[@]}" "$DIST"/obrian-* "${EXTRA_ARGS[@]}")

echo
echo "==> Publishing GitHub release v$VERSION"
TAG="v$VERSION"
if ! command -v gh >/dev/null 2>&1; then
  echo "WARNING: gh CLI not found — skipping the GitHub release" >&2
elif gh release view "$TAG" >/dev/null 2>&1; then
  echo "  release $TAG already exists — leaving it as-is"
else
  NOTES_ARGS=(--generate-notes)
  CHANGELOG="$PKG_DIR/changelog/$VERSION.md"
  if [[ -e "$CHANGELOG" ]] && ! grep -q 'TODO' "$CHANGELOG"; then
    NOTES_ARGS=(--notes-file "$CHANGELOG")
  else
    echo "WARNING: no finished changelog/$VERSION.md — using generated notes" >&2
  fi
  # gh creates the tag on the default branch when missing; the tag push then
  # triggers pypi.yaml, which no-ops because this version is already on PyPI.
  gh release create "$TAG" --title "OBrian $VERSION" "${NOTES_ARGS[@]}" \
    && echo "  https://github.com/$(gh repo view --json nameWithOwner -q .nameWithOwner)/releases/tag/$TAG"
fi

echo
echo "Released $NAME $VERSION. Verify: https://pypi.org/project/$NAME/"
