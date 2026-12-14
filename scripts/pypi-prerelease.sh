#!/usr/bin/env bash
# Build packages/libs/obrian and validate the distributions are PyPI-ready.
#
# Usage:
#   ./scripts/pypi-prerelease.sh          # build + twine check + metadata scan
#   ./scripts/pypi-prerelease.sh --clean  # wipe dist/ first (removes stale artifacts)
#
# Checks:
#   1. `uv build` produces wheel + sdist
#   2. `twine check` passes on every artifact
#   3. No PEP 508 direct references (pkg @ url) in wheel metadata — PyPI rejects them
#   4. No stale/foreign distributions left in dist/ (e.g. old open_brain_runtime builds)
#   5. pyproject version is well-formed and (warns) if already published on PyPI
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PKG_DIR="$REPO_ROOT/packages/libs/obrian"
DIST="$PKG_DIR/dist"

if [[ "${1:-}" == "--clean" ]]; then
  rm -rf "$DIST"
fi
mkdir -p "$DIST"

echo "==> Building $PKG_DIR"
(cd "$PKG_DIR" && uv build)

echo
echo "==> Artifacts in dist/:"
ls -1 "$DIST"

echo
echo "==> twine check"
(cd "$PKG_DIR" && uvx --from twine twine check "$DIST"/*)

echo
echo "==> Checking project version"
read -r NAME VERSION < <(python3 - "$PKG_DIR/pyproject.toml" <<'PY'
import sys, tomllib
with open(sys.argv[1], "rb") as f:
    p = tomllib.load(f)["project"]
print(p["name"], p["version"])
PY
)
if [[ ! "$VERSION" =~ ^[0-9]+\.[0-9]+\.[0-9]+([.-][A-Za-z0-9.]+)?$ ]]; then
  echo "ERROR: version '$VERSION' in pyproject.toml is not a valid release version" >&2
  exit 1
fi
if [[ "$VERSION" == "0.0.0" || "$VERSION" == "0.0.1" ]]; then
  echo "WARNING: version $VERSION looks like a placeholder — bump before releasing" >&2
fi
LATEST=$(curl -sf "https://pypi.org/pypi/$NAME/json" | python3 -c "import json,sys; print(json.load(sys.stdin)['info']['version'])" 2>/dev/null || echo "")
if [[ -n "$LATEST" ]]; then
  echo "  $NAME $VERSION (latest on PyPI: $LATEST)"
  if curl -sf "https://pypi.org/pypi/$NAME/$VERSION/json" -o /dev/null; then
    echo "WARNING: $NAME $VERSION is already published on PyPI" >&2
  fi
else
  echo "  $NAME $VERSION (new package — name is free on PyPI)"
fi

echo
echo "==> Checking changelog entry (used as the GitHub release notes)"
CHANGELOG="$PKG_DIR/changelog/$VERSION.md"
if [[ -e "$CHANGELOG" ]]; then
  if grep -q 'TODO' "$CHANGELOG"; then
    echo "WARNING: $CHANGELOG still contains TODO markers" >&2
  else
    echo "  changelog/$VERSION.md present"
  fi
else
  echo "WARNING: missing changelog/$VERSION.md — the GitHub release step will fall back to generated notes" >&2
fi

echo
echo "==> Scanning wheel metadata for direct references (PyPI rejects 'pkg @ url')"
FAIL=0
for whl in "$DIST"/*.whl; do
  if python3 - "$whl" <<'PY'
import sys, zipfile
z = zipfile.ZipFile(sys.argv[1])
meta = [n for n in z.namelist() if n.endswith("METADATA")][0]
for line in z.read(meta).decode().splitlines():
    if line.startswith("Requires-Dist:") and " @ " in line:
        print(f"  DIRECT REF: {line}")
        sys.exit(1)
PY
  then :; else
    FAIL=1
  fi
done
[[ $FAIL -eq 0 ]] && echo "  clean — no direct references"

# Warn about non-obrian artifacts that would be uploaded by `twine upload dist/*`
stray=$(find "$DIST" -maxdepth 1 -type f ! -name '.*' ! -name 'obrian-*' | wc -l | tr -d ' ')
if [[ "$stray" != "0" ]]; then
  echo
  echo "WARNING: $stray non-obrian file(s) in dist/ — 'twine upload dist/*' would publish them:"
  find "$DIST" -maxdepth 1 -type f ! -name '.*' ! -name 'obrian-*' -exec basename {} \;
  echo "Remove them or upload with: twine upload dist/obrian-*"
fi

echo
echo "Done. To publish: ./scripts/pypi-release.sh   # from repo root"
