#!/usr/bin/env bash
# Cut a semver release: bump the package version, create the changelog entry,
# commit and tag. Optionally publish to PyPI.
#
# Usage:
#   scripts/github-action-release.sh <X.Y.Z> [--desktop <Y.Z.W>] [--push] [--pypi]
#
#   <X.Y.Z>          new obrian (python) version — must be > current
#   --desktop V      also bump obrian-desktop to V
#   --push           push the commit and tag when done
#   --pypi           build wheels/sdists and publish to PyPI (obrian, and
#                    obrian-desktop too when --desktop is given)
#
# PyPI auth: set UV_PUBLISH_TOKEN (or PYPI_TOKEN) to an API token scoped to
# both projects, or configure `uv publish` keyring credentials beforehand.
#
# The script refuses to overwrite an existing changelog/<version>.md —
# released versions are immutable.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY_PYPROJECT="$ROOT/packages/python/pyproject.toml"
PY_CHANGELOG_DIR="$ROOT/packages/python/changelog"
PY_CHANGELOG_INDEX="$ROOT/packages/python/CHANGELOG.md"
DS_PYPROJECT="$ROOT/packages/desktop/pyproject.toml"
DS_CHANGELOG="$ROOT/packages/desktop/CHANGELOG.md"

usage() { sed -n '2,14p' "$0"; exit "${1:-0}"; }

VERSION=""
DESKTOP_VERSION=""
DO_PUSH=0
DO_PYPI=0
while [[ $# -gt 0 ]]; do
    case "$1" in
        --desktop) DESKTOP_VERSION="$2"; shift 2 ;;
        --push) DO_PUSH=1; shift ;;
        --pypi) DO_PYPI=1; shift ;;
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

bump() { # bump <pyproject> <new-version>
    local file="$1" new="$2" old
    old="$(current "$file")"
    [[ "$old" != "$new" ]] || { echo "error: $file already at $new"; exit 1; }
    # only the [project] version line (first match)
    python3 - "$file" "$new" <<'PY'
import re, sys
path, new = sys.argv[1], sys.argv[2]
text = open(path).read()
text2, n = re.subn(r'^version = "[^"]+"', f'version = "{new}"', text, count=1, flags=re.M)
assert n == 1, "version field not found"
open(path, "w").write(text2)
PY
    echo "  $file: $old → $new"
}

# --- python package ---------------------------------------------------------
PY_OLD="$(current "$PY_PYPROJECT")"
CHANGELOG_FILE="$PY_CHANGELOG_DIR/$VERSION.md"
[[ -e "$CHANGELOG_FILE" ]] && { echo "error: $CHANGELOG_FILE already exists — version is released"; exit 1; }
[[ -e "$PY_CHANGELOG_DIR" ]] || mkdir -p "$PY_CHANGELOG_DIR"

bump "$PY_PYPROJECT" "$VERSION"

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

# --- desktop package (optional) ----------------------------------------------
if [[ -n "$DESKTOP_VERSION" ]]; then
    [[ "$DESKTOP_VERSION" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]] || { echo "error: --desktop must be X.Y.Z"; exit 1; }
    bump "$DS_PYPROJECT" "$DESKTOP_VERSION"
    printf '\n## %s — TODO summary\n' "$DESKTOP_VERSION" >> "$DS_CHANGELOG"
fi

# --- lockfile + commit + tag ---------------------------------------------------
(cd "$ROOT/packages/python" && uv lock >/dev/null)

TAG="v$VERSION"
git rev-parse -q --verify "refs/tags/$TAG" >/dev/null && { echo "error: tag $TAG already exists"; exit 1; }

add=("$PY_PYPROJECT" "$PY_CHANGELOG_DIR/$VERSION.md" "$PY_CHANGELOG_INDEX"
     "$ROOT/packages/python/uv.lock")
[[ -n "$DESKTOP_VERSION" ]] && add+=("$DS_PYPROJECT" "$DS_CHANGELOG")
git add "${add[@]}"

git commit -m "chore(release): obrian $VERSION${DESKTOP_VERSION:+, desktop $DESKTOP_VERSION}"
git tag -a "$TAG" -m "obrian $VERSION"

echo
echo "Release $TAG prepared."
echo "  - filled in: $PY_CHANGELOG_DIR/$VERSION.md and the CHANGELOG.md index"

if [[ $DO_PYPI -eq 1 ]]; then
    if grep -q 'TODO' "$PY_CHANGELOG_FILE"; then
        echo "warning: $PY_CHANGELOG_FILE still contains TODO markers"
    fi
    for pkg in "obrian:$VERSION" ${DESKTOP_VERSION:+"obrian-desktop:$DESKTOP_VERSION"}; do
        name="${pkg%%:*}"; ver="${pkg##*:}"
        if curl -sf "https://pypi.org/pypi/$name/$ver/json" -o /dev/null; then
            echo "error: $name $ver is already on PyPI — releases are immutable"; exit 1
        fi
    done
    DIST="$ROOT/dist"
    rm -rf "$DIST" && mkdir -p "$DIST"

    token_args=()
    if [[ -n "${PYPI_TOKEN:-${UV_PUBLISH_TOKEN:-}}" ]]; then
        token_args+=(--token "${PYPI_TOKEN:-$UV_PUBLISH_TOKEN}")
    fi

    echo "==> Building obrian $VERSION"
    (cd "$ROOT/packages/python" && uv build --out-dir "$DIST" >/dev/null)
    echo "==> Publishing obrian $VERSION to PyPI"
    uv publish "${token_args[@]}" "$DIST"/obrian-*.whl "$DIST"/obrian-*.tar.gz

    if [[ -n "$DESKTOP_VERSION" ]]; then
        echo "==> Building obrian-desktop $DESKTOP_VERSION"
        (cd "$ROOT/packages/desktop" && uv build --out-dir "$DIST" >/dev/null)
        echo "==> Publishing obrian-desktop $DESKTOP_VERSION to PyPI"
        uv publish "${token_args[@]}" "$DIST"/obrian_desktop-*.whl "$DIST"/obrian_desktop-*.tar.gz
    fi
fi

[[ $DO_PUSH -eq 1 ]] && { git push origin HEAD:master && git push origin "$TAG"; }
echo "Done."
