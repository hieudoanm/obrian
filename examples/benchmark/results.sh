#!/usr/bin/env bash
# Download benchmark notebook artifacts produced by .github/workflows/workers.yaml.
#
# Usage (from anywhere — paths resolve relative to this script):
#   ./results.sh              # artifacts from the latest workers.yaml run
#   ./results.sh eeg          # latest artifact of suite=eeg (any recent run)
#   ./results.sh meg --list   # just list matching artifacts, don't download
#   ./results.sh ieeg         # iEEG suite artifact
#   ./results.sh fnirs        # fNIRS suite artifact
#   ./results.sh fmri         # fMRI suite artifact
#
# Downloaded files are flattened into this directory, overwriting previous
# results (executed notebooks, results/*.obrian, figures/*.{png,svg}).
#
# Requires: gh CLI authenticated against hieudoanm/obrian.
set -euo pipefail

REPO="hieudoanm/obrian"
SUITE="${1:-all}"
LIST_ONLY=0
[[ "${2:-}" == "--list" ]] && LIST_ONLY=1

case "$SUITE" in
  all|eeg|meg|ieeg|fnirs|fmri) ;;
  *) echo "usage: $0 [all|eeg|meg|ieeg|fnirs|fmri] [--list]" >&2; exit 2 ;;
esac

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEST="$HERE/artifacts"
mkdir -p "$DEST"

# Artifact name pattern for the requested suite.
if [[ "$SUITE" == "all" ]]; then
  PATTERN="benchmark-notebooks-*"
else
  PATTERN="benchmark-notebooks-$SUITE"
fi

# Find the newest completed workers.yaml run that has a matching artifact.
RUN_ID=""
while IFS= read -r id; do
  NAMES=$(gh api "repos/$REPO/actions/runs/$id/artifacts" --paginate \
    -q '.artifacts[].name' 2>/dev/null || true)
  if [[ "$SUITE" == "all" ]]; then
    MATCH=$(echo "$NAMES" | grep -c '^benchmark-notebooks-' || true)
  else
    MATCH=$(echo "$NAMES" | grep -cx "$PATTERN" || true)
  fi
  if [[ "$MATCH" -gt 0 ]]; then
    RUN_ID="$id"
    break
  fi
done < <(gh run list --repo "$REPO" --workflow workers.yaml --limit 20 \
  --json databaseId,status,conclusion -q '.[] | select(.status=="completed") | .databaseId')

if [[ -z "$RUN_ID" ]]; then
  echo "No completed workers.yaml run with artifact '$PATTERN' found." >&2
  echo "Trigger one first: ./scripts/github-action-work.sh $SUITE" >&2
  exit 1
fi

echo "Run: $RUN_ID  (artifact pattern: $PATTERN)"
gh run view "$RUN_ID" --repo "$REPO" \
  --json displayTitle,conclusion,createdAt \
  -q '"\(.displayTitle) — \(.conclusion) — \(.createdAt)"'

if [[ "$LIST_ONLY" -eq 1 ]]; then
  gh api "repos/$REPO/actions/runs/$RUN_ID/artifacts" --paginate \
    -q '.artifacts[] | select(.name | test("benchmark-notebooks-")) | .name'
  exit 0
fi

gh run download "$RUN_ID" --repo "$REPO" --dir "$DEST/$RUN_ID" --pattern "$PATTERN"

# Flatten into this directory, overwriting previous results/figures/notebooks.
shopt -s nullglob
for d in "$DEST/$RUN_ID"/benchmark-notebooks-*/; do
  cp -Rf "$d". "$HERE/"
done
rm -rf "$DEST/$RUN_ID"

echo
echo "Updated $HERE with artifacts from run $RUN_ID:"
find "$HERE/results" "$HERE/figures" -type f 2>/dev/null | sort
