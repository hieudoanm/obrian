#!/usr/bin/env bash
# Cut a semver release: bump the package version, create the changelog entry,
# commit and tag. PyPI publishing is handled by .github/workflows/pypi.yaml
# (trusted publishing, gated by the `pypi` environment) on tag push.
#
# Usage:
#   scripts/github-action-pypi.sh <X.Y.Z> [--push]
#
#   <X.Y.Z>   new obrian version — must be > current
#   --push    push the commit and tag when done (triggers CI + PyPI publish)
#
# The script refuses to overwrite an existing changelog/<version>.md —
# released versions are immutable.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY_PYPROJECT="$ROOT/packages/python/pyproject.toml"
PY_CHANGELOG_DIR="$ROOT/packages/python/changelog"
PY_CHANGELOG_INDEX="$ROOT/packages/python/CHANGELOG.md"

usage() { sed -n '2,13p' "$0"; exit "${1:-0}"; }

VERSION=""
DO_PUSH=0
while [[ $# -gt 0 ]]; do
    case "$1" in
        --push) DO_PUSH=1; shift ;;
        -h|--help) usage 0 ;;
        *) [[ -z "$VERSION" ]] && VERSION="$1" || usage 1; shift ;;
    esac
done
[[ -n "$VERSION" ]] || usage 1
[[ "$VERSION" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]] || { echo "error: version must be X.Y.Z semver"; exit 1; }

cd "$ROOT"

current() { # current version of a pyproject
    grep -m1 '^version = ' "$1" | sed -E 's/version = "([^"]+)"/\1/'
}

# --- python package ---------------------------------------------------------
PY_OLD="$(current "$PY_PYPROJECT")"
CHANGELOG_FILE="$PY_CHANGELOG_DIR/$VERSION.md"
[[ -e "$CHANGELOG_FILE" ]] && { echo "error: $CHANGELOG_FILE already exists — version is released"; exit 1; }
[[ -e "$PY_CHANGELOG_DIR" ]] || mkdir -p "$PY_CHANGELOG_DIR"

python3 - "$PY_PYPROJECT" "$VERSION" <<'PY'
import re, sys
path, new = sys.argv[1], sys.argv[2]
text = open(path).read()
text2, n = re.subn(r'^version = "[^"]+"', f'version = "{new}"', text, count=1, flags=re.M)
assert n == 1, "version field not found"
open(path, "w").write(text2)
PY
echo "  $PY_PYPROJECT: $PY_OLD → $VERSION"

cat > "$CHANGELOG_FILE" <<EOF
# OBrian $VERSION

<!-- Describe what changed since $PY_OLD. Sections: Added / Changed / Fixed / Removed -->
EOF

# index entry at the top of the list
python3 - "$PY_CHANGELOG_INDEX" "$VERSION" <<'PY'
import sys
path, version = sys.argv[1], sys.argv[2]
lines = open(path).read().splitlines(keepends=True)
for i, line in enumerate(lines):
    if line.startswith("- ["):
        lines.insert(i, f"- [{version}](changelog/{version}.md) — TODO summary\n")
        break
open(path, "w").writelines(lines)
PY

# --- lockfile + commit + tag ---------------------------------------------------
(cd "$ROOT/packages/python" && uv lock >/dev/null)

TAG="v$VERSION"
git rev-parse -q --verify "refs/tags/$TAG" >/dev/null && { echo "error: tag $TAG already exists"; exit 1; }

git add "$PY_PYPROJECT" "$PY_CHANGELOG_DIR/$VERSION.md" "$PY_CHANGELOG_INDEX" \
        "$ROOT/packages/python/uv.lock"

git commit -m "chore(release): obrian $VERSION"
git tag -a "$TAG" -m "obrian $VERSION"

echo
echo "Release $TAG prepared."
echo "  - filled in: $PY_CHANGELOG_DIR/$VERSION.md and the CHANGELOG.md index"
echo "  - pushing the tag triggers CI + the PyPI publish workflow (environment approval)"
[[ $DO_PUSH -eq 1 ]] && { git push origin HEAD:master && git push origin "$TAG"; }
echo "Done."
