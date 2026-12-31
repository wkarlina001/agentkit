#!/usr/bin/env bash
# Create the dedicated interpreter that run_python uses, with the usual data packages.
# Keeping model-written code out of the project's own environment means a bad `pip install`
# or a stray `rm` inside the workspace cannot break agentkit itself.
set -euo pipefail

VENV="${AGENTKIT_SANDBOX_VENV:-$HOME/.venvs/agentkit-sandbox}"
PACKAGES=(pandas pyarrow matplotlib duckdb)

if ! command -v uv >/dev/null 2>&1; then
  echo "uv is required (https://docs.astral.sh/uv/)" >&2
  exit 1
fi

if [ ! -x "$VENV/bin/python" ]; then
  echo "creating $VENV"
  uv venv "$VENV" --python 3.12
fi
echo "installing ${PACKAGES[*]}"
# --compile-bytecode: otherwise the first `import pandas` in every run recompiles for seconds
uv pip install --compile-bytecode --python "$VENV/bin/python" "${PACKAGES[@]}" "$@"
"$VENV/bin/python" - <<'EOF'
import importlib.util as u
mods = ["pandas", "pyarrow", "matplotlib", "duckdb"]
print("sandbox ok:", " ".join(m for m in mods if u.find_spec(m)))
EOF
echo "run_python will use $VENV/bin/python (see config/tools.yaml to change it)"
