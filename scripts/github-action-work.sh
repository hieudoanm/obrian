#!/usr/bin/env bash
# Trigger the Workers workflow (.github/workflows/workers.yaml) which executes
# the examples/benchmark notebooks end-to-end on real checkpoints.
#
# Usage:
#   ./scripts/github-action-work.sh            # run both EEG + MEG benchmark notebooks
#   ./scripts/github-action-work.sh eeg        # EEG notebook only (all EEG-contract models)
#   ./scripts/github-action-work.sh meg        # MEG notebook only (megxl, bbl)
#   ./scripts/github-action-work.sh ieeg       # iEEG notebook only (16 models)
#   ./scripts/github-action-work.sh fnirs      # fNIRS notebook only (4 models)
#   ./scripts/github-action-work.sh fmri       # fMRI notebook only (brainlm)
#   ./scripts/github-action-work.sh all --watch# also watch the run until it finishes
#
# Requires: gh CLI authenticated against hieudoanm/obrian.
set -euo pipefail

SUITE="${1:-all}"
case "$SUITE" in
  all|eeg|meg|ieeg|fnirs|fmri) ;;
  *) echo "usage: $0 [all|eeg|meg|ieeg|fnirs|fmri] [--watch]" >&2; exit 2 ;;
esac
shift || true

REPO="hieudoanm/obrian"

gh workflow run workers.yaml --repo "$REPO" -f "suite=$SUITE"
echo "Triggered workers.yaml (suite=$SUITE) on $REPO"

if [[ "${1:-}" == "--watch" ]]; then
  sleep 5
  RUN_ID=$(gh run list --repo "$REPO" --workflow workers.yaml --limit 1 --json databaseId -q '.[0].databaseId')
  echo "Watching run $RUN_ID …"
  gh run watch "$RUN_ID" --repo "$REPO" --exit-status
fi
