#!/usr/bin/env bash
# Sync canonical branding into packages/landing/public/.
#
#   assets/branding/svg/logo.svg    -> public/logo.svg
#   assets/branding/svg/favicon.svg -> public/favicon.svg
#   assets/branding/svg/og.svg      -> public/og.png (1200x630, needs rsvg-convert)
#   assets/branding/png/logo.png    -> public/logo.png
#   public/logo.svg                 -> public/favicon.ico (needs rsvg-convert + magick)
#
# No-op when the repo has no packages/landing/public directory.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BRANDING_SVG="$REPO_ROOT/assets/branding/svg"
BRANDING_PNG="$REPO_ROOT/assets/branding/png"
PUBLIC_DIR="$REPO_ROOT/packages/landing/public"

if [ ! -d "$PUBLIC_DIR" ]; then
  echo "no packages/landing/public — nothing to sync"
  exit 0
fi

cp "$BRANDING_SVG/logo.svg" "$PUBLIC_DIR/logo.svg"
cp "$BRANDING_SVG/favicon.svg" "$PUBLIC_DIR/favicon.svg"
echo "synced logo.svg + favicon.svg -> $PUBLIC_DIR"

if [ -f "$BRANDING_PNG/logo.png" ]; then
  cp "$BRANDING_PNG/logo.png" "$PUBLIC_DIR/logo.png"
  echo "synced logo.png -> $PUBLIC_DIR"
fi

# og.png is optional — rendered from the canonical og.svg.
if [ -f "$BRANDING_SVG/og.svg" ]; then
  if command -v rsvg-convert >/dev/null 2>&1; then
    rsvg-convert -w 1200 -h 630 -o "$PUBLIC_DIR/og.png" "$BRANDING_SVG/og.svg"
    echo "rendered og.png"
  else
    echo "skip og.png (needs rsvg-convert)"
  fi
fi

# favicon.ico is optional — browsers fall back to favicon.svg.
# Prefer favicon.svg (the real favicon mark); fall back to logo.svg.
FAVICON_SRC="$PUBLIC_DIR/favicon.svg"
[ -f "$FAVICON_SRC" ] || FAVICON_SRC="$PUBLIC_DIR/logo.svg"
if command -v rsvg-convert >/dev/null 2>&1 && command -v magick >/dev/null 2>&1; then
  tmp="$(mktemp -d)"
  rsvg-convert -w 256 -h 256 "$FAVICON_SRC" -o "$tmp/favicon-256.png"
  magick "$tmp/favicon-256.png" -define icon:auto-resize=256,128,64,48,32,16 \
    "$PUBLIC_DIR/favicon.ico"
  rm -rf "$tmp"
  echo "rendered favicon.ico (from $(basename "$FAVICON_SRC"))"
else
  echo "skip favicon.ico (needs rsvg-convert + magick)"
fi
