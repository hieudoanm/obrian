#!/usr/bin/env bash
# Release packages/python to PyPI.
#
# Usage:
#   ./scripts/python-release.sh                  # prerelease checks, then upload
#   ./scripts/python-release.sh --dry-run        # prerelease checks only (alias for prerelease script)
#   ./scripts/python-release.sh --skip-existing  # upload even if the version is already on PyPI
#   extra args are passed through to `twine upload` (e.g. --repository testpypi)
#
# Requires: PyPI credentials via TWINE_USERNAME/TWINE_PASSWORD or
#           ~/.pypirc / keyring (see `twine upload --help`).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PKG_DIR="$REPO_ROOT/packages/python"
DIST="$PKG_DIR/dist"
PRERELEASE="$REPO_ROOT/scripts/python-prerelease.sh"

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
    echo "Bump the version in packages/python/pyproject.toml, or pass --skip-existing." >&2
    exit 1
  fi
fi

echo
echo "==> Uploading dist/obrian-* to PyPI"
(cd "$PKG_DIR" && uvx --from twine twine upload "$DIST"/obrian-* "${EXTRA_ARGS[@]}")

echo
echo "Released $NAME $VERSION. Verify: https://pypi.org/project/$NAME/"
