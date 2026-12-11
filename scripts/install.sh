#!/usr/bin/env bash
# Install obr (OBrian) — https://github.com/hieudoanm/obrian
#
#   curl -fsSL https://raw.githubusercontent.com/hieudoanm/obrian/master/scripts/install.sh | bash
#
# Options (env vars):
#   EXTRAS      pip extras to install (default: hf,models,braindecode)
#   OBR_BIN_DIR where the obr binary goes with pip/pipx (default: ~/.local/bin)
set -euo pipefail

REPO="hieudoanm/obrian"
PKG="obrian"
EXTRAS="${EXTRAS:-hf,models,braindecode}"
SPEC="${PKG}[${EXTRAS}]"
BIN_DIR="${OBR_BIN_DIR:-$HOME/.local/bin}"

ts() { date '+%Y-%m-%dT%H:%M:%S%z'; }
log()   { printf '[%s] [INFO ] %s\n' "$(ts)" "$*"; }
warn()  { printf '[%s] [WARN ] %s\n' "$(ts)" "$*" >&2; }
die()   { printf '[%s] [ERROR] %s\n' "$(ts)" "$*" >&2; exit 1; }

usage() {
  cat <<'EOF'
Usage: install.sh [--help] [EXTRAS]

Installs the obr CLI from PyPI.

  EXTRAS   comma-separated pip extras (default: hf,models,braindecode)
           available: hf, models, braindecode, universal-brain, brainlm,
                     serve, sdk, dev

Environment:
  EXTRAS       same as the positional arg
  OBR_BIN_DIR  bin dir for pip installs (default ~/.local/bin)

Examples:
  curl -fsSL https://raw.githubusercontent.com/hieudoanm/obrian/master/scripts/install.sh | bash
  curl -fsSL .../install.sh | bash -s -- serve,sdk     # minimal + REST API
  EXTRAS=hf,models,universal-brain bash install.sh
EOF
  exit "${1:-0}"
}

for arg in "$@"; do
  case "$arg" in
    -h|--help) usage 0 ;;
    -*) die "unknown flag: $arg (try --help)" ;;
    *) EXTRAS="$arg"; SPEC="${PKG}[${EXTRAS}]" ;;
  esac
done

log "Installing ${SPEC}"

# Preferred: uv tool — isolated env, obr on PATH
if command -v uv >/dev/null 2>&1; then
  log "using uv tool install"
  uv tool install "${SPEC}"
elif command -v pipx >/dev/null 2>&1; then
  log "using pipx install"
  pipx install "${SPEC}" || pipx install --force "${SPEC}"
elif command -v pip3 >/dev/null 2>&1 || command -v pip >/dev/null 2>&1; then
  PIP="$(command -v pip3 || command -v pip)"
  log "using $PIP install --user"
  "$PIP" install --user "${SPEC}"
  warn "installed to user site — ensure $BIN_DIR is on PATH"
  warn "consider 'pipx install ${SPEC}' or 'uv tool install ${SPEC}' instead"
else
  die "need uv, pipx or pip — install one first (https://docs.astral.sh/uv/)"
fi

if ! command -v obr >/dev/null 2>&1; then
  warn "'obr' not on PATH yet — open a new shell or add ~/.local/bin to PATH"
fi

log "done. try: obr version && obr search"
