#!/usr/bin/env bash
# Build-from-source install for obrian (dev environment).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT/packages/cli"

uv sync --extra dev
uv run obr --help

echo "Done. Activate with: cd $ROOT/packages/cli && uv run obr ..."
