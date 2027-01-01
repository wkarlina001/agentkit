#!/usr/bin/env bash
# Install an agentkit job as a macOS launchd user agent.
#   scripts/install_launchd.sh               # weekly field digest (watch), Monday 08:30
#   scripts/install_launchd.sh evals         # weekly live evals with a notification, Sunday 21:00
#   WEEKDAY=3 HOUR=9 MINUTE=0 scripts/install_launchd.sh [watch|evals]
#   scripts/install_launchd.sh [watch|evals] --uninstall
# Ollama must be running at that time: `brew services start ollama` keeps it up across logins.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DOMAIN="gui/$(id -u)"
JOB=watch
UNINSTALL=0
for arg in "$@"; do
  case "$arg" in
    watch|evals) JOB="$arg" ;;
    --uninstall) UNINSTALL=1 ;;
    *) echo "usage: $0 [watch|evals] [--uninstall]" >&2; exit 1 ;;
  esac
done
LABEL="com.agentkit.$JOB"
PLIST="$HOME/Library/LaunchAgents/$LABEL.plist"

if [[ "$UNINSTALL" == 1 ]]; then
  launchctl bootout "$DOMAIN/$LABEL" 2>/dev/null || true
  rm -f "$PLIST"
  echo "removed $PLIST"
  exit 0
fi

UV="$(command -v uv || true)"
if [[ -z "$UV" ]]; then
  echo "uv not found on PATH" >&2
  exit 1
fi

case "$JOB" in
  watch) D_WEEKDAY=1; D_HOUR=8;  D_MINUTE=30 ;;   # Monday morning
  evals) D_WEEKDAY=0; D_HOUR=21; D_MINUTE=0  ;;   # Sunday evening: the matrix takes 20 to 40 minutes
esac
WEEKDAY="${WEEKDAY:-$D_WEEKDAY}"   # 0 = Sunday ... 6 = Saturday
HOUR="${HOUR:-$D_HOUR}"
MINUTE="${MINUTE:-$D_MINUTE}"

mkdir -p "$HOME/Library/LaunchAgents" "$ROOT/runs"
sed -e "s|__ROOT__|$ROOT|g" \
    -e "s|__UV__|$UV|g" \
    -e "s|__WEEKDAY__|$WEEKDAY|g" \
    -e "s|__HOUR__|$HOUR|g" \
    -e "s|__MINUTE__|$MINUTE|g" \
    "$ROOT/scripts/launchd/$LABEL.plist.template" > "$PLIST"

launchctl bootout "$DOMAIN/$LABEL" 2>/dev/null || true
launchctl bootstrap "$DOMAIN" "$PLIST"
echo "installed $PLIST ($JOB): weekday $WEEKDAY at $(printf '%02d:%02d' "$HOUR" "$MINUTE")"
echo "run it now:   launchctl kickstart -k $DOMAIN/$LABEL"
echo "log:          $ROOT/runs/launchd-$JOB.log"
