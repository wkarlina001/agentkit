#!/usr/bin/env bash
# Cut a release: tests, secrets scan, the eval matrix as the release gate, CHANGELOG entry, tag.
#   scripts/release.sh 0.2.0                # runs the full matrix on the default profile (20 to 40 min)
#   scripts/release.sh 0.2.0 --skip-matrix  # reuse the latest matrix instead of running one
# Nothing is pushed; the last line prints the push command.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

VERSION="${1:?usage: scripts/release.sh X.Y.Z [--skip-matrix]}"
VERSION="${VERSION#v}"
SKIP_MATRIX=0
[[ "${2:-}" == "--skip-matrix" ]] && SKIP_MATRIX=1

[[ -z "$(git status --porcelain)" ]] || { echo "working tree is not clean" >&2; exit 1; }
[[ "$(git branch --show-current)" == "main" ]] || { echo "release from main" >&2; exit 1; }
git rev-parse -q --verify "refs/tags/v$VERSION" >/dev/null && { echo "tag v$VERSION exists" >&2; exit 1; }

echo "== secrets scan"; scripts/check_secrets.sh
echo "== unit tests";   uv run --no-sync pytest -q -p no:warnings
if (( ! SKIP_MATRIX )); then
  echo "== eval matrix (release gate)"
  uv run --no-sync agentkit evals matrix --quiet --gate
fi

MATRIX="$(ls evals/reports/*-matrix.md 2>/dev/null | sort | tail -1 || true)"
PREV_TAG="$(git describe --tags --abbrev=0 2>/dev/null || true)"
DATE="$(date +%F)"

# Version in pyproject.toml (and the lockfile's own record of it).
perl -0pi -e "s/^version = \"[^\"]*\"/version = \"$VERSION\"/m" pyproject.toml
uv lock --quiet 2>/dev/null || true

{
  echo "## v$VERSION ($DATE)"
  echo
  echo "### Changes"
  if [[ -n "$PREV_TAG" ]]; then git log --no-merges --pretty='- %s' "$PREV_TAG..HEAD"; else git log --no-merges --pretty='- %s' | head -40; fi
  echo
  if [[ -n "$MATRIX" ]]; then
    echo "### Model matrix ($(basename "$MATRIX"))"
    echo
    sed -n '/^| suite/,/^$/p' "$MATRIX"
    sed -n '/^## Operations/,$p' "$MATRIX" | sed 's/^## /### /'
  fi
  echo
} > /tmp/agentkit-release-notes.md

if [[ -f CHANGELOG.md ]]; then
  { echo "# Changelog"; echo; cat /tmp/agentkit-release-notes.md; sed '1{/^# Changelog$/d;}' CHANGELOG.md | sed '1{/^$/d;}'; } > CHANGELOG.new
else
  { echo "# Changelog"; echo; cat /tmp/agentkit-release-notes.md; } > CHANGELOG.new
fi
mv CHANGELOG.new CHANGELOG.md
rm -f /tmp/agentkit-release-notes.md

git add pyproject.toml uv.lock CHANGELOG.md evals/reports/*-matrix.md 2>/dev/null || true
git commit -q -m "Release v$VERSION" -m "Co-Authored-By: Claude Fable 5.1 <noreply@anthropic.com>"
git tag -a "v$VERSION" -m "agentkit v$VERSION"
echo "tagged v$VERSION. Push with: git push origin main --tags"
