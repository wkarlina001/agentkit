#!/usr/bin/env bash
# Refuse to publish credentials or personal data. Scans tracked and untracked files (default),
# the staged files (--staged, used by the pre-commit hook), or the paths given.
#   scripts/check_secrets.sh                 # whole tree, as CI runs it
#   scripts/check_secrets.sh --staged        # what `git commit` is about to record
#   scripts/check_secrets.sh README.md docs/ # specific files
# Exit 1 with the offending lines when anything matches. Add a pattern to ALLOW for a legitimate hit.
set -euo pipefail
cd "$(dirname "$0")/.."

MODE=tree
if [[ "${1:-}" == "--staged" ]]; then MODE=staged; shift; fi

# API keys and tokens, private keys, absolute home paths (they carry a user name), e-mail addresses.
PATTERNS='sk-ant-[A-Za-z0-9_-]{8,}|sk-[A-Za-z0-9]{24,}|gh[pousr]_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16}|xox[baprs]-[A-Za-z0-9-]{10,}|AIza[0-9A-Za-z_-]{30,}|-----BEGIN [A-Z ]*PRIVATE KEY|/Users/[A-Za-z0-9._-]+/|/home/[A-Za-z0-9._-]+/|[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}'
# Hits that are fine: documented placeholders and the no-reply addresses used in commits.
ALLOW='noreply@anthropic\.com|@users\.noreply\.github\.com|@example\.(com|org|net)|/Users/(you|<you>|USER|\$USER|name)/|/home/(you|<you>|USER|\$USER|name)/|\[REDACTED'

list_files() {
  if (( $# )); then
    for p in "$@"; do
      if [[ -d "$p" ]]; then find "$p" -type f; else printf '%s\n' "$p"; fi
    done
  elif [[ "$MODE" == staged ]]; then
    git diff --cached --name-only --diff-filter=ACMR
  else
    { git ls-files; git ls-files --others --exclude-standard; } | sort -u
  fi
}

status=0
while IFS= read -r f; do
  [[ -f "$f" ]] || continue
  case "$f" in
    *.png|*.jpg|*.jpeg|*.gif|*.pdf|*.parquet|*.sqlite|*.lance|*.zip|*.gz|uv.lock) continue ;;
  esac
  hits=$(grep -n -E -o "$PATTERNS" "$f" 2>/dev/null | grep -v -E "$ALLOW" || true)
  if [[ -n "$hits" ]]; then
    echo "$f:"
    echo "$hits" | head -5 | sed 's/^/  /'
    status=1
  fi
done < <(list_files "$@")

if (( status )); then
  echo "credentials or personal data found; remove them or extend ALLOW in scripts/check_secrets.sh" >&2
fi
exit $status
