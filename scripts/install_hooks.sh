#!/usr/bin/env bash
# Install the git pre-commit hook: every commit is scanned for credentials and personal data.
#   scripts/install_hooks.sh
#   scripts/install_hooks.sh --uninstall
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
HOOK="$ROOT/.git/hooks/pre-commit"

if [[ "${1:-}" == "--uninstall" ]]; then
  rm -f "$HOOK"
  echo "removed $HOOK"
  exit 0
fi

mkdir -p "$ROOT/.git/hooks"
cat > "$HOOK" <<'EOF'
#!/usr/bin/env bash
# agentkit: refuse commits that contain credentials or personal data (scripts/check_secrets.sh).
exec "$(git rev-parse --show-toplevel)/scripts/check_secrets.sh" --staged
EOF
chmod +x "$HOOK"
echo "installed $HOOK"
