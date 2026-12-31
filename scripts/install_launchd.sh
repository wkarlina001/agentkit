#!/usr/bin/env bash
# Install the weekly field-watcher job as a macOS launchd user agent.
#   scripts/install_launchd.sh              # Monday 08:30 (override: WEEKDAY=3 HOUR=9 MINUTE=0 ...)
#   scripts/install_launchd.sh --uninstall
# Ollama must be running at that time: `brew services start ollama` keeps it up across logins.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
LABEL=com.agentkit.watch
PLIST="$HOME/Library/LaunchAgents/$LABEL.plist"
DOMAIN="gui/$(id -u)"

if [[ "${1:-}" == "--uninstall" ]]; then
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

WEEKDAY="${WEEKDAY:-1}"   # 0 = Sunday ... 6 = Saturday
HOUR="${HOUR:-8}"
MINUTE="${MINUTE:-30}"

mkdir -p "$HOME/Library/LaunchAgents" "$ROOT/runs"
sed -e "s|__ROOT__|$ROOT|g" \
    -e "s|__UV__|$UV|g" \
    -e "s|__WEEKDAY__|$WEEKDAY|g" \
    -e "s|__HOUR__|$HOUR|g" \
    -e "s|__MINUTE__|$MINUTE|g" \
    "$ROOT/scripts/launchd/$LABEL.plist.template" > "$PLIST"

launchctl bootout "$DOMAIN/$LABEL" 2>/dev/null || true
launchctl bootstrap "$DOMAIN" "$PLIST"
echo "installed $PLIST: weekday $WEEKDAY at $(printf '%02d:%02d' "$HOUR" "$MINUTE")"
echo "run it now:   launchctl kickstart -k $DOMAIN/$LABEL"
echo "log:          $ROOT/runs/launchd-watch.log"
