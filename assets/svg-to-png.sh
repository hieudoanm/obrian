#!/usr/bin/env bash
# Render every assets/*/svg/*.svg to a same-named PNG in the sibling png/ dir.
# Requires rsvg-convert (brew install librsvg).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
command -v rsvg-convert >/dev/null 2>&1 || {
  echo "rsvg-convert is required but not installed (brew install librsvg)" >&2
  exit 1
}

found=0
for svg in "$ROOT"/*/svg/*.svg; do
  [ -e "$svg" ] || continue
  found=1
  dir="$(dirname "$(dirname "$svg")")/png"
  mkdir -p "$dir"
  out="$dir/$(basename "${svg%.svg}").png"
  # render at 4x the SVG's declared size (default 512)
  rsvg-convert -w 2048 "$svg" -o "$out"
  echo "$svg -> $out"
done
[ "$found" -eq 1 ] || echo "no SVGs under assets/*/svg/"
