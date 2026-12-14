#!/usr/bin/env bash
# Cut a release for the version already set in pyproject.toml.
#
# You bump the version and write the changelog yourself; this script validates
# them, regenerates the lockfile, commits and tags. PyPI publishing is handled
# by .github/workflows/pypi.yaml (trusted publishing, gated by the `pypi`
# environment) on tag push.
#
# Usage:
#   scripts/github-action-pypi.sh <X.Y.Z> [--push]
#
#   <X.Y.Z>   must equal the version in packages/libs/obrian/pyproject.toml
#   --push    push the commit and tag when done (triggers CI + PyPI publish)
#
# Requires, before running:
#   - packages/libs/obrian/pyproject.toml version = X.Y.Z
#   - packages/libs/obrian/changelog/X.Y.Z.md filled in (not the TODO template)
#   - CHANGELOG.md index entry for X.Y.Z
#
# Refuses if the changelog file, tag, or a PyPI release for this version
# already exists — released versions are immutable.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY_PYPROJECT="$ROOT/packages/libs/obrian/pyproject.toml"
PY_CHANGELOG_DIR="$ROOT/packages/libs/obrian/changelog"
PY_CHANGELOG_INDEX="$ROOT/packages/libs/obrian/CHANGELOG.md"

usage() { sed -n '2,22p' "$0"; exit "${1:-0}"; }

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

current() { grep -m1 '^version = ' "$1" | sed -E 's/version = "([^"]+)"/\1/'; }

PY_VERSION="$(current "$PY_PYPROJECT")"
[[ "$PY_VERSION" == "$VERSION" ]] || {
    echo "error: pyproject.toml is at $PY_VERSION, not $VERSION — bump it yourself first"
    exit 1
}

CHANGELOG_FILE="$PY_CHANGELOG_DIR/$VERSION.md"
[[ -e "$CHANGELOG_FILE" ]] || {
    echo "error: missing $CHANGELOG_FILE — write the changelog entry first"
    exit 1
}
grep -q 'TODO' "$CHANGELOG_FILE" && {
    echo "error: $CHANGELOG_FILE still contains TODO markers — finish it first"
    exit 1
}
grep -q "changelog/$VERSION.md" "$PY_CHANGELOG_INDEX" || {
    echo "error: CHANGELOG.md has no index entry for $VERSION — add one first"
    exit 1
}

TAG="v$VERSION"
git rev-parse -q --verify "refs/tags/$TAG" >/dev/null && { echo "error: tag $TAG already exists"; exit 1; }
if curl -sf "https://pypi.org/pypi/obrian/$VERSION/json" -o /dev/null; then
    echo "error: obrian $VERSION is already on PyPI — releases are immutable"
    exit 1
fi

# --- lockfile + commit + tag ---------------------------------------------------
(cd "$ROOT/packages/libs/obrian" && uv lock >/dev/null)

git add "$PY_PYPROJECT" "$PY_CHANGELOG_DIR/$VERSION.md" "$PY_CHANGELOG_INDEX" \
        "$ROOT/packages/libs/obrian/uv.lock"

if git diff --cached --quiet; then
    echo "  release files already committed — tagging HEAD"
else
    git commit -m "chore(release): obrian $VERSION"
fi
git tag -a "$TAG" -m "obrian $VERSION"

echo
echo "Release $TAG prepared."
echo "  - pushing the tag triggers CI + the PyPI publish workflow (environment approval)"
[[ $DO_PUSH -eq 1 ]] && { git push origin HEAD:master && git push origin "$TAG"; }
echo "Done."
